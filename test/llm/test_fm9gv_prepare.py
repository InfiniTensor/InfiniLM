"""Inject failure at each graph boundary in the production state transaction."""

import os
from pathlib import Path
import subprocess


def test_graph_prepare_retry(tmp_path):
    root = Path(__file__).resolve().parents[1]
    binary = tmp_path / "prepare_retry"
    subprocess.run(
        [os.environ.get("CXX", "c++"), "-std=c++17", "-I", str(root.parent / "csrc/models/fm9gv"),
         str(root / "native/fm9gv_prepare_retry.cc"), "-o", str(binary)],
        check=True,
    )
    subprocess.run([str(binary)], check=True)
