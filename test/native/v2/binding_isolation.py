"""Run in a fresh interpreter against both installed extension targets."""

import importlib
import sys

import _infinilm

assert not hasattr(_infinilm, "NativeServingEngine")
assert "infinilm.v2._native_v2" not in sys.modules

_native_v2 = importlib.import_module("infinilm.v2._native_v2")

assert _native_v2.NativeServingEngine.__module__ == "infinilm.v2._native_v2"
assert not issubclass(_native_v2.NativeServingEngine, _infinilm.InferEngine)
