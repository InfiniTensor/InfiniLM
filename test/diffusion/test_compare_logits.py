"""`compare_logits.py` must refuse runs that did not follow the truth's trajectory."""

import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

SCRIPT = Path(__file__).with_name("compare_logits.py")
VOCAB = 16


def logits(*rows):
    return np.stack([np.arange(VOCAB, dtype=np.float32) + row for row in rows])


def write_case(prefix, *, prompt_ids, step1_transfer, resolved_block):
    """One record with the keys both recorders save; the logits are all equal."""
    np.savez(
        f"{prefix}_0.npz",
        prompt_ids=np.asarray(prompt_ids, dtype=np.int64),
        step1_transfer=np.asarray(step1_transfer, dtype=bool),
        resolved_block=np.asarray(resolved_block, dtype=np.int64),
        prompt_logits=logits(*prompt_ids),
        preview_full_mask_logits=logits(0, 1),
        replay_logits=logits(*resolved_block),
        next_preview_logits=logits(0, 1),
    )


def run(*args):
    return subprocess.run(
        [sys.executable, str(SCRIPT), *args],
        capture_output=True,
        text=True,
    )


def test_same_trajectory_is_compared(tmp_path):
    write_case(
        tmp_path / "truth",
        prompt_ids=[3, 4],
        step1_transfer=[True],
        resolved_block=[7, 8],
    )
    write_case(
        tmp_path / "candidate",
        prompt_ids=[3, 4],
        step1_transfer=[True],
        resolved_block=[7, 8],
    )

    result = run(
        f"--truth={tmp_path / 'truth'}",
        f"candidate={tmp_path / 'candidate'}",
        "--cases",
        "0",
    )

    assert result.returncode == 0, result.stderr
    assert "Mean KL from the truth" in result.stdout


@pytest.mark.parametrize(
    ("field", "other_value"),
    [
        ("prompt_ids", [3, 5]),
        ("step1_transfer", [False]),
        ("resolved_block", [7, 9]),
    ],
)
def test_different_trajectory_is_rejected(tmp_path, field, other_value):
    """Equal logits do not make two different trajectories comparable.

    Every array has the same shape, so a shape check alone lets the run through
    and reports a mean KL of 0.
    """
    cases = {"prompt_ids": [3, 4], "step1_transfer": [True], "resolved_block": [7, 8]}
    write_case(tmp_path / "truth", **cases)
    write_case(tmp_path / "candidate", **{**cases, field: other_value})

    result = run(
        f"--truth={tmp_path / 'truth'}",
        f"candidate={tmp_path / 'candidate'}",
        "--cases",
        "0",
    )

    assert result.returncode != 0
    assert f"`{field}` differs" in result.stderr
    assert "Mean KL" not in result.stdout
