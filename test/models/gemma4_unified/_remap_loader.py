"""Load gemma4_unified_remap.py without importing the infinilm package.

The remap module is intentionally dependency-free (tensor math is injected),
but ``infinilm/__init__.py`` eagerly imports the compiled ``_infinilm`` native
extension.  Loading the module by path keeps these unit tests runnable on a
checkout where the native extension has not been built (CI, CPU-only boxes).
"""

import importlib.util
from pathlib import Path

_MODULE_PATH = (
    Path(__file__).resolve().parents[3]
    / "python"
    / "infinilm"
    / "gemma4_unified_remap.py"
)


def load_remap_module():
    spec = importlib.util.spec_from_file_location(
        "gemma4_unified_remap", str(_MODULE_PATH)
    )
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module
