"""Shared runner for the gemma4_unified inference smoke tests.

The real 48-layer forward lives in a compiled native harness (the C++ model
has no Python wrapper).  The competition verification harness prints one
``LOGITS <modality> ... finite=PASS/FAIL ... std=...`` line per modality.

A checkout normally has neither the harness nor the 24 GB checkpoint, so the
three modality tests skip with an explicit reason.  On a competition node set
``GEMMA4_HARNESS`` (path to the harness binary) and ``GEMMA4_CHECKPOINT`` to
enable the real smoke checks.  Device / no-fallback assertions are delegated
to the harness op trace, which records the implementation index of every op.
"""

import os
import re
import shutil
import subprocess
from pathlib import Path


def harness_path():
    override = os.environ.get("GEMMA4_HARNESS")
    if override:
        return Path(override) if Path(override).is_file() else None
    for candidate in (
        "/tmp/p1_real_mars",
        "/tmp/p1_real_harness",
    ):
        if Path(candidate).is_file():
            return Path(candidate)
    return shutil.which("p1_real_harness")


def checkpoint_available():
    override = os.environ.get("GEMMA4_CHECKPOINT")
    if override:
        return Path(override).exists()
    return Path("/data/gemma-4-12B-it/model.safetensors").exists()


def infer_prerequisites():
    """Return a skip reason, or None when the real smoke test can run."""
    if harness_path() is None:
        return (
            "no gemma4 native harness (set GEMMA4_HARNESS to the compiled "
            "harness binary to enable)"
        )
    if not checkpoint_available():
        return (
            "no gemma-4 checkpoint (set GEMMA4_CHECKPOINT or place "
            "model.safetensors under /data/gemma-4-12B-it)"
        )
    return None


def run_modality(modality, timeout=1500):
    """Run the harness for one modality and parse its logits verdict.

    Returns (finite_ok, std).  Raises AssertionError if the harness output
    does not contain a verdict line (so a broken harness cannot silently pass).
    """
    harness = harness_path()
    proc = subprocess.run(
        [str(harness), modality],
        capture_output=True,
        text=True,
        timeout=timeout,
        cwd="/data",
    )
    output = proc.stdout + proc.stderr
    match = re.search(
        rf"LOGITS\s+{re.escape(modality)}\b.*?\bfinite=(PASS|FAIL)\b"
        rf".*?\bstd=([0-9.eE+-]+|nan|-?inf)",
        output,
    )
    if not match:
        raise AssertionError(
            f"harness produced no LOGITS verdict for {modality!r}; "
            f"returncode={proc.returncode}\n{output[-1500:]}"
        )
    std_text = match.group(2)
    std = float(std_text) if std_text.lower() != "nan" else float("nan")
    # Device assertion (competition gate 16.3): the harness must report where
    # the forward ran.  Set GEMMA4_EXPECT_DEVICE (e.g. "mars") to also pin the
    # backend, so a silent CPU run cannot pass the smoke test.
    device_match = re.search(r"\bdevice=([A-Za-z][A-Za-z0-9_]*):(\d+)\b", output)
    if not device_match:
        raise AssertionError(
            "harness output has no device=<backend>:<index> line; "
            "cannot confirm which backend executed the forward"
        )
    backend = device_match.group(1)
    expected = os.environ.get("GEMMA4_EXPECT_DEVICE")
    if expected and backend.lower() != expected.lower():
        raise AssertionError(
            f"harness ran on backend {backend!r}, expected {expected!r}"
        )
    return match.group(1) == "PASS", std
