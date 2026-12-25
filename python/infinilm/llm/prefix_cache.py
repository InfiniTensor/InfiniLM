"""Prefix-cache block hashing utilities."""

import hashlib
import os
from collections.abc import Sequence

import numpy as np
import xxhash

BlockHash = bytes
EMPTY_BLOCK_HASH = b""

_HASH_SCHEMA = b"InfiniLM-prefix-cache-v1\0"
# Media-aware schema: only used for blocks that carry multimodal placeholders, so
# text-only blocks keep the v1 digest byte-for-byte (no cache invalidation).
_HASH_SCHEMA_MM = b"InfiniLM-prefix-cache-mm-v1\0"
_EMPTY_PARENT_MARKER = b"\0"

_MM_CACHE_ENV = "INFINILM_MM_PREFIX_CACHE"


def mm_prefix_cache_enabled() -> bool:
    """Media-aware prefix caching for multimodal requests.

    Off by default: reusing a cached multimodal prefix additionally requires the
    model side to agree on the cached block boundary (see the scheduler TODOs).
    Set ``INFINILM_MM_PREFIX_CACHE=1`` to enable once that is validated.
    """
    return os.environ.get(_MM_CACHE_ENV, "0") == "1"


def media_content_digest(data: bytes) -> BlockHash:
    """Digest media payloads so the same image/audio hits across turns."""
    return hashlib.sha256(data).digest()


def mm_mapping_digest(mapping: dict) -> BlockHash:
    """Digest for one ``mm_token_index_mappings`` entry.

    Prefers an explicit ``digest`` computed from the media payload by the
    input-processing side; otherwise falls back to the media ``identifier``
    (URL/path/hash id), which is stable across turns for the same media but
    cannot see byte-level differences behind a reused identifier.
    """
    for key in ("digest", "media_digest"):
        digest = mapping.get(key)
        if isinstance(digest, (bytes, bytearray)) and len(digest) == 32:
            return bytes(digest)
    identifier = mapping.get("identifier")
    return hashlib.sha256(f"id:{identifier}".encode()).digest()


def block_mm_items(
    mm_items: Sequence[dict] | None, block_start: int, block_end: int
) -> tuple:
    """Slice media spans overlapping ``[block_start, block_end)`` into
    block-local ``(start, end, digest)`` triples.

    Spans crossing a block boundary are split, so a block's hash only depends on
    the media content that actually covers its tokens.
    """
    local = []
    for mapping in mm_items or ():
        start = int(mapping["start_index"])
        end = int(mapping["end_index"])
        lo, hi = max(start, block_start), min(end, block_end)
        if lo >= hi:
            continue
        local.append((lo - block_start, hi - block_start, mm_mapping_digest(mapping)))
    return tuple(sorted(local))


def hash_block_tokens(
    token_ids: Sequence[int],
    parent_hash: BlockHash = EMPTY_BLOCK_HASH,
    mm_items: Sequence[tuple] = (),
) -> BlockHash:
    """Hash one full token block, chained to its parent prefix.

    ``mm_items`` are block-local ``(start, end, digest)`` triples produced by
    :func:`block_mm_items`. When empty the digest is identical to the v1
    text-only schema.
    """
    if parent_hash and len(parent_hash) != 16:
        raise ValueError("parent_hash must be a 128-bit digest")

    token_array = np.asarray(token_ids, dtype="<i4")
    hasher = xxhash.xxh3_128()
    hasher.update(_HASH_SCHEMA if not mm_items else _HASH_SCHEMA_MM)
    hasher.update(parent_hash or _EMPTY_PARENT_MARKER)
    hasher.update(len(token_array).to_bytes(4, "little"))
    hasher.update(token_array.tobytes())
    if mm_items:
        hasher.update(len(mm_items).to_bytes(4, "little"))
        for start, end, digest in mm_items:
            hasher.update(int(start).to_bytes(4, "little"))
            hasher.update(int(end).to_bytes(4, "little"))
            hasher.update(bytes(digest))
    return hasher.digest()


# --- model-side cache boundary: bidirectional media spans ---------------------
#
# Some multimodal towers attend bidirectionally *inside* a media span (e.g.
# ``gemma4_unified`` sets ``use_bidirectional_attention="vision"``). A KV block
# covering only part of such a span was necessarily computed without the rest of
# the span, so its K/V is not the K/V of a full forward pass. Spans flagged
# ``bidirectional`` in ``mm_token_index_mappings`` are therefore atomic with
# respect to the prefix cache:
#   * a publish stops before a span that the current pass did not compute whole
#     (:func:`publishable_block_count`), and
#   * a prefix hit never stops strictly inside such a span
#     (:func:`clamp_hit_blocks`).
# Both helpers are pure functions of the mapping metadata, so the contract is
# testable without a device.


def _bidirectional_spans(mm_items: Sequence[dict] | None) -> list[tuple[int, int]]:
    """Request-local ``[start, end)`` token spans that attend bidirectionally.

    A negative ``start`` means this request only holds the tail of the span (a
    truncated resume), which keeps its original value so callers can tell that
    the span head is missing. Overlapping spans are merged into their union so
    clamping stays well defined.
    """
    spans = []
    for mapping in mm_items or ():
        if not mapping.get("bidirectional"):
            continue
        start = int(mapping["start_index"])
        end = int(mapping["end_index"])
        if end > max(start, 0):
            spans.append((start, end))
    spans.sort()
    merged: list[tuple[int, int]] = []
    for start, end in spans:
        if merged and start <= merged[-1][1]:
            merged[-1] = (merged[-1][0], max(merged[-1][1], end))
        else:
            merged.append((start, end))
    return merged


def _has_truncated_head(spans: list[tuple[int, int]]) -> bool:
    """True when this request only holds the tail of a bidirectional span."""
    return any(start < 0 for start, _ in spans)


def publishable_block_count(
    mm_items: Sequence[dict] | None,
    num_computed_tokens: int,
    block_size: int,
    num_blocks: int,
) -> int:
    """Largest block count this pass may publish given bidirectional spans.

    A published block set is a contiguous prefix of tokens, so it may end either
    before a bidirectional span starts or after the span ends - never on a token
    inside the span. A request holding only the tail of a span publishes
    nothing: no block of it saw the span head, and the block table cannot skip
    holes.
    """
    target = min(max(0, num_computed_tokens) // block_size, num_blocks)
    spans = _bidirectional_spans(mm_items)
    if _has_truncated_head(spans):
        return 0
    # Relax until the boundary is outside every span: cutting to a later span's
    # start can itself land inside an earlier span.
    changed = True
    while changed:
        changed = False
        for start, end in spans:
            if max(0, start) < target * block_size < end:
                target = max(0, start) // block_size
                changed = True
    return target


def clamp_hit_blocks(
    mm_items: Sequence[dict] | None,
    requested_blocks: int,
    block_size: int,
) -> int:
    """Clamp a prefix hit so it never stops strictly inside a bidirectional span.

    The hit covers tokens ``[0, hit * block_size)``; it must end before the span
    starts or after the span ends, otherwise the resumed prefill would recompute
    K/V for tokens whose cached blocks never saw the whole span.
    """
    hit = max(0, requested_blocks)
    spans = _bidirectional_spans(mm_items)
    if _has_truncated_head(spans):
        return 0
    changed = True
    while changed:
        changed = False
        for start, end in spans:
            if max(0, start) < hit * block_size < end:
                hit = max(0, start) // block_size
                changed = True
    return hit
