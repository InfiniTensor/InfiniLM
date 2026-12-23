"""Check the installed extensions in a fresh interpreter after either build."""

import argparse
import importlib
import importlib.util
import sys

import _infinilm

parser = argparse.ArgumentParser()
parser.add_argument("--legacy-only", action="store_true")
args = parser.parse_args()

assert not hasattr(_infinilm, "NativeServingEngine")
assert "infinilm.v2._native_v2" not in sys.modules

if args.legacy_only:
    assert importlib.util.find_spec("infinilm.v2._native_v2") is None
else:
    _native_v2 = importlib.import_module("infinilm.v2._native_v2")
    assert _native_v2.NativeServingEngine.__module__ == "infinilm.v2._native_v2"
    assert not issubclass(_native_v2.NativeServingEngine, _infinilm.InferEngine)
