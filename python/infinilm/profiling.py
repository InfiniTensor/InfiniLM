"""Opt-in host phase scopes that share the native InfiniRT capture session."""

import ctypes
import os
from contextlib import contextmanager
from pathlib import Path

_runtime = None
_recording = False
_report_modes = os.getenv("INFINILM_LOG_EXECUTION") == "1"
_seen_modes = set()


def enabled():
    return _recording


@contextmanager
def capture(
    output_path,
    *,
    library="libinfinirt.so",
    sample_period=1,
    capacity=65536,
    device_markers=False,
    binary=False,
):
    """Collect scopes in the process using the supplied InfiniRT library."""
    global _runtime, _recording
    if _runtime is not None:
        raise RuntimeError("An InfiniRT profiling session is already active")
    if not 1 <= sample_period < 2**31 or capacity < 1:
        raise ValueError("Expected a positive sample period and capacity")

    lib = ctypes.CDLL(str(library))
    lib.infini_rt_profile_start.argtypes = [
        ctypes.c_uint32,
        ctypes.c_size_t,
        ctypes.c_int,
    ]
    lib.infini_rt_profile_start.restype = ctypes.c_int
    stop = lib.infini_rt_profile_stop_binary if binary else lib.infini_rt_profile_stop
    stop.argtypes = [ctypes.c_char_p]
    stop.restype = ctypes.c_int
    if binary:
        lib.infini_rt_profile_set_enabled.argtypes = [ctypes.c_int]
        lib.infini_rt_profile_set_enabled.restype = ctypes.c_int
    lib.infini_rt_profile_begin.argtypes = [ctypes.c_char_p, ctypes.c_uint64]
    lib.infini_rt_profile_begin.restype = ctypes.c_void_p
    lib.infini_rt_profile_variant.argtypes = [ctypes.c_void_p, ctypes.c_uint32]
    lib.infini_rt_profile_variant.restype = None
    lib.infini_rt_profile_end.argtypes = [ctypes.c_void_p, ctypes.c_int]
    lib.infini_rt_profile_end.restype = None

    result = lib.infini_rt_profile_start(sample_period, capacity, int(device_markers))
    if result:
        raise RuntimeError(f"Could not start InfiniRT profiling (status {result})")
    _runtime = lib
    _recording = True
    try:
        yield
    finally:
        _recording = False
        _runtime = None
        result = stop(bytes(Path(output_path)))
        if result:
            raise RuntimeError(f"Could not export InfiniRT profiling (status {result})")


def set_enabled(recording):
    """Toggle all producer threads at a quiescent binary-capture boundary."""
    global _recording
    if _runtime is None:
        raise RuntimeError("No active InfiniRT profiling session")
    if _recording != recording:
        result = _runtime.infini_rt_profile_set_enabled(int(recording))
        if result:
            raise RuntimeError(f"Could not toggle InfiniRT profiling (status {result})")
        _recording = recording


@contextmanager
def phase(name, count=0):
    """Record a same-thread phase. The yielded callable attaches a path value."""
    lib = _runtime
    if lib is None or not _recording:
        yield None
        return
    span = lib.infini_rt_profile_begin(name.encode("ascii"), count)
    status = -1
    try:
        yield lambda variant: lib.infini_rt_profile_variant(span, variant)
        status = 0
    finally:
        lib.infini_rt_profile_end(span, status)


def native_forward(forward, model_input):
    """Observe the actual native forward and its reported execution mode."""
    if not enabled():
        result = forward(model_input)
        if _report_modes:
            report = getattr(result, "execution_report", None) or {}
            key = (
                report.get("mode"),
                report.get("device_graph_segments"),
                report.get("host_segments"),
                report.get("fallback_reason"),
            )
            if key not in _seen_modes:
                _seen_modes.add(key)
                print(
                    "Native forward mode, device segments, host segments, fallback",
                    key,
                    flush=True,
                )
        return result
    ids = model_input.input_ids
    tokens = int(ids.numel()) if ids is not None else 0
    with phase("dynamic_shape", tokens) as set_variant:
        result = forward(model_input)
        report = getattr(result, "execution_report", None) or {}
        mode = report.get("mode")
        if mode == "device_graph":
            set_variant(1)
        elif mode == "eager":
            fallback = report.get("fallback_reason")
            set_variant(3 if fallback and fallback != "graphs_disabled" else 2)
        elif mode in ("mixed_graph", "hybrid"):
            set_variant(4)
        elif mode == "host_replay":
            set_variant(6)
        return result
