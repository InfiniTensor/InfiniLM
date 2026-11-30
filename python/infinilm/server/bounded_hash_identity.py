"""Verified deployment evidence for bounded-hash calibration compatibility.

This module has no native imports. GPU evidence is gathered only when an
opted-in backend starts; CPU tests exercise the file and compatibility rules.
"""

import ctypes
import hashlib
import importlib
import json
import os
import struct
import uuid
from pathlib import Path

TOKENIZER_FILES = (
    "tokenizer.json",
    "tokenizer.model",
    "tokenizer_config.json",
    "special_tokens_map.json",
    "added_tokens.json",
    "vocab.json",
    "merges.txt",
    "chat_template.jinja",
)


def digest(value):
    """Hash canonical JSON without nonfinite values."""
    return hashlib.sha256(
        json.dumps(
            value,
            sort_keys=True,
            ensure_ascii=False,
            separators=(",", ":"),
            allow_nan=False,
        ).encode()
    ).hexdigest()


def file_sha256(path):
    """Hash files in bounded memory, including large native libraries."""
    result = hashlib.sha256()
    with Path(path).open("rb") as source:
        for chunk in iter(lambda: source.read(1024 * 1024), b""):
            result.update(chunk)
    return result.hexdigest()


def model_metadata(model_dir):
    """Fingerprint model headers without reading tensor payloads."""
    directory = Path(model_dir)
    index_path = directory / "model.safetensors.index.json"
    if index_path.is_file():
        names = sorted(set(json.loads(index_path.read_text())["weight_map"].values()))
    else:
        names = sorted(p.name for p in directory.glob("*.safetensors"))
    if not names:
        # Some TP1 loaders use PyTorch checkpoints without safetensors headers.
        weights = {p.name: file_sha256(p) for p in sorted(directory.glob("*.bin"))}
        if not weights:
            raise ValueError("The routing identity requires readable model weights.")
        return {
            "config_sha256": file_sha256(directory / "config.json"),
            "weights": weights,
        }
    shards = {}
    for name in names:
        path = directory / name
        with path.open("rb") as source:
            size = struct.unpack("<Q", source.read(8))[0]
            header_bytes = source.read(size)
        header = json.loads(header_bytes)
        tensor_bytes = sum(
            value["data_offsets"][1] - value["data_offsets"][0]
            for key, value in header.items()
            if key != "__metadata__"
        )
        shards[name] = {
            "file_size": path.stat().st_size,
            "header_sha256": hashlib.sha256(header_bytes).hexdigest(),
            "tensor_bytes": tensor_bytes,
        }
    return {
        "config_sha256": file_sha256(directory / "config.json"),
        "model_index_sha256": file_sha256(index_path) if index_path.exists() else None,
        "shards": shards,
    }


def tokenizer_metadata(model_dir):
    """Fingerprint every present tokenizer and chat-template artifact."""
    directory = Path(model_dir)
    result = {
        name: file_sha256(directory / name)
        for name in TOKENIZER_FILES
        if (directory / name).is_file()
    }
    if not result:
        raise ValueError("Tokenizer artifacts are required for routing identity.")
    return result


def metax_device_evidence(tp_size=1):
    """Query the assigned runtime device without trusting a hardware label."""
    import torch

    maca = Path(os.environ.get("MACA_PATH", "/opt/maca")).resolve()
    runtime_path = next(
        (
            path
            for path in (maca / "lib/libmcruntime.so", maca / "lib64/libmcruntime.so")
            if path.is_file()
        ),
        None,
    )
    if runtime_path is None:
        raise ValueError("The MetaX runtime library is missing.")
    runtime = ctypes.CDLL(str(runtime_path))

    def call(name, *arguments):
        status = getattr(runtime, name)(*arguments)
        if status:
            raise ValueError(f"MetaX identity query `{name}` failed: {status}.")

    count = ctypes.c_int()
    call("mcGetDeviceCount", ctypes.byref(count))
    if (
        tp_size not in (1, 2)
        or count.value != tp_size
        or torch.cuda.device_count() != tp_size
    ):
        raise ValueError(f"TP{tp_size} requires exactly {tp_size} visible devices.")
    previous = ctypes.c_int()
    call("mcGetDevice", ctypes.byref(previous))
    ranks, specs = [], []
    try:
        for rank in range(tp_size):
            call("mcSetDevice", rank)
            bus = ctypes.create_string_buffer(64)
            device_uuid = (ctypes.c_ubyte * 16)()
            total, free = ctypes.c_size_t(), ctypes.c_size_t()
            call("mcDeviceGetPCIBusId", bus, len(bus), rank)
            call("mcDeviceGetUuid", device_uuid, rank)
            call("mcMemGetInfo", ctypes.byref(free), ctypes.byref(total))
            properties = torch.cuda.get_device_properties(rank)
            specs.append(
                {
                    "name": properties.name,
                    "total_memory_bytes": total.value,
                    "torch_total_memory_bytes": properties.total_memory,
                }
            )
            ranks.append(
                {
                    "logical_device": rank,
                    "pci_bus": bus.value.decode(),
                    "device_uuid": "GPU-" + str(uuid.UUID(bytes=bytes(device_uuid))),
                }
            )
    finally:
        call("mcSetDevice", previous.value)
    if (
        any(spec != specs[0] for spec in specs)
        or len({r["device_uuid"] for r in ranks}) != tp_size
    ):
        raise ValueError("TP rank hardware or UUID coverage mismatch")
    if tp_size == 2:
        return {
            "common": {"tp_size": tp_size, "rank_hardware": specs},
            "ranks": ranks,
            "runtime_path": str(runtime_path.resolve()),
            "runtime_sha256": file_sha256(runtime_path),
            "torch_preload_requested": os.environ.get("INFINILM_PRELOAD_TORCH") == "1",
        }
    return {
        "common": {
            "name": properties.name,
            "total_memory_bytes": total.value,
            "torch_total_memory_bytes": properties.total_memory,
        },
        "device_uuid": "GPU-" + str(uuid.UUID(bytes=bytes(device_uuid))),
        "pci_bus": bus.value.decode(),
        "logical_device": 0,
        "runtime_path": str(runtime_path.resolve()),
        "runtime_sha256": file_sha256(runtime_path),
        "torch_preload_requested": os.environ.get("INFINILM_PRELOAD_TORCH") == "1",
    }


def nvidia_device_evidence(tp_size=1):
    """Identify each visible CUDA rank and the CUDA runtime actually mapped by torch."""
    import torch

    if tp_size not in (1, 2) or torch.cuda.device_count() != tp_size:
        raise ValueError(
            f"TP{tp_size} requires exactly {tp_size} visible CUDA devices."
        )
    torch.cuda.init()
    mapped = set()
    for line in Path("/proc/self/maps").read_text().splitlines():
        path = line.split()[-1]
        if "/libcudart.so" in path and Path(path).is_file():
            mapped.add(str(Path(path).resolve()))
    if len(mapped) != 1:
        raise ValueError(f"Expected one mapped CUDA runtime, got {sorted(mapped)}")
    runtime_path = Path(mapped.pop())
    runtime = ctypes.CDLL(str(runtime_path))
    driver = ctypes.CDLL("libcuda.so.1")
    if driver.cuInit(0):
        raise ValueError("CUDA driver initialization failed")

    def call(name, *args):
        status = getattr(runtime, name)(*args)
        if status:
            raise ValueError(f"CUDA identity query `{name}` failed: {status}")

    count = ctypes.c_int()
    call("cudaGetDeviceCount", ctypes.byref(count))
    if count.value != tp_size:
        raise ValueError("CUDA runtime and Torch disagree on device count")
    previous = ctypes.c_int()
    call("cudaGetDevice", ctypes.byref(previous))
    ranks, specs = [], []
    try:
        for rank in range(tp_size):
            call("cudaSetDevice", rank)
            bus, device_uuid = ctypes.create_string_buffer(64), (ctypes.c_ubyte * 16)()
            total, free = ctypes.c_size_t(), ctypes.c_size_t()
            call("cudaDeviceGetPCIBusId", bus, len(bus), rank)
            device = ctypes.c_int()
            if driver.cuDeviceGetByPCIBusId(ctypes.byref(device), bus):
                raise ValueError("CUDA driver PCI identity lookup failed")
            if driver.cuDeviceGetUuid(device_uuid, device):
                raise ValueError("CUDA driver UUID lookup failed")
            call("cudaMemGetInfo", ctypes.byref(free), ctypes.byref(total))
            properties = torch.cuda.get_device_properties(rank)
            specs.append(
                {
                    "name": properties.name,
                    "total_memory_bytes": total.value,
                    "torch_total_memory_bytes": properties.total_memory,
                }
            )
            ranks.append(
                {
                    "logical_device": rank,
                    "pci_bus": bus.value.decode(),
                    "device_uuid": "GPU-" + str(uuid.UUID(bytes=bytes(device_uuid))),
                }
            )
    finally:
        call("cudaSetDevice", previous.value)
    if (
        any(spec != specs[0] for spec in specs)
        or len({r["device_uuid"] for r in ranks}) != tp_size
    ):
        raise ValueError("TP rank hardware or UUID coverage mismatch")
    evidence = {
        "runtime_path": str(runtime_path),
        "runtime_sha256": file_sha256(runtime_path),
        "torch_preload_requested": os.environ.get("INFINILM_PRELOAD_TORCH") == "1",
    }
    if tp_size == 2:
        return {
            "common": {"tp_size": tp_size, "rank_hardware": specs},
            "ranks": ranks,
            **evidence,
        }
    return {"common": specs[0], **ranks[0], **evidence}


def device_evidence(device, tp_size, hardware_id):
    """Select the device-specific identity provider once at backend startup."""
    if device in {"nvidia", "cuda"}:
        return nvidia_device_evidence(tp_size)
    if device == "metax":
        return metax_device_evidence(tp_size)
    if tp_size == 1:
        return {"common": {"device": device, "hardware_id": hardware_id, "tp_size": 1}}
    raise ValueError(
        "Use TP1 on this device. TP2 layout verification supports NVIDIA and MetaX."
    )


def deployment_identity(hardware, model, layout):
    """Bind calibration to the installed sources, mapped binaries and physical model."""
    import sys

    package = Path(__file__).resolve().parents[1]
    extension = Path(importlib.import_module("_infinilm").__file__).resolve()
    if extension.parent != package.parent:
        raise ValueError(
            "The native extension and Python package must come from one installation."
        )
    mapped = set()
    for line in Path("/proc/self/maps").read_text().splitlines():
        fields = line.split(maxsplit=5)
        if len(fields) == 6 and fields[-1].startswith("/"):
            mapped.add(Path(fields[-1]).resolve())
    libs = [
        extension,
        *(
            package / "_lib" / (name + ".so")
            for name in (
                "libinfinilm_runtime",
                "libinfinirt",
                "libinfiniops",
                "libinfiniccl",
            )
        ),
    ]
    native = {}
    for p in libs:
        matches = {x for x in mapped if x.name == p.resolve().name}
        if matches != {p.resolve()}:
            raise ValueError(
                f"Load `{p.name}` from the same installation as `infinilm`."
            )
        native[p.name] = file_sha256(p)
    for p in mapped:
        if p.name in {"sampling.so", "libtvm_ffi.so"} or p.name.startswith(
            ("libnccl.so", "libmccl.so")
        ):
            if p.name in native:
                raise ValueError(f"Multiple loaded libraries are named `{p.name}`.")
            native[p.name] = file_sha256(p)
    sources = {
        str(p.relative_to(package)): file_sha256(p)
        for p in sorted(package.rglob("*.py"))
    }
    torch = sys.modules.get("torch")
    return {
        "schema_version": 1,
        "model": model,
        "layout": layout,
        "package_sha256": digest(sources),
        "native_sha256": native,
        "hardware": hardware["common"],
        "runtime_sha256": hardware.get("runtime_sha256"),
        "torch": str(torch.__version__) if torch else None,
    }


def write_identity(path, identity):
    """Atomically publish a local receipt when the deployment requests one."""
    import tempfile

    path = Path(path)
    with tempfile.NamedTemporaryFile("w", dir=path.parent, delete=False) as tmp:
        json.dump(identity, tmp, indent=2)
        tmp.write("\n")
    os.replace(tmp.name, path)
