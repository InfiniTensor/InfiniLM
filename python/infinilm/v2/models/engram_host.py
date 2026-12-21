"""Read-only, rank-local Engram shards in mapped Hygon host memory."""

import ctypes as ct
import logging
import math
import mmap
import weakref

import torch


def _release(lib, rank, mapping, address):
    with torch.cuda.device(rank):
        status = lib.hipHostUnregister(address)
    if status:
        logging.error("hipHostUnregister failed for Engram rank %d: %d", rank, status)
    else:
        mapping.close()


class HostEngramShard:
    """Own a private mapping through the last use of its device alias."""

    def __init__(self, shape, rank, populate):
        if torch.cuda.current_device() != rank:
            raise ValueError("Map Engram shards on the consuming rank")
        self.rank = rank
        self.shape = shape
        self.nbytes = math.prod(shape)
        lib = ct.CDLL("libgalaxyhip.so")
        mapping = mmap.mmap(
            -1, self.nbytes, flags=mmap.MAP_ANONYMOUS | mmap.MAP_PRIVATE
        )
        if hasattr(mapping, "madvise") and hasattr(mmap, "MADV_HUGEPAGE"):
            mapping.madvise(mmap.MADV_HUGEPAGE)
        # Populate (and fault in) only the rank's pages before pinning them.
        populate(torch.frombuffer(mapping, dtype=torch.uint8).view(shape))
        address = ct.c_void_p(ct.addressof(ct.c_char.from_buffer(mapping)))
        status = lib.hipHostRegister(address, ct.c_size_t(self.nbytes), 2)  # Mapped
        if status:
            raise RuntimeError(
                f"hipHostRegister failed for rank {rank}, {self.nbytes} bytes: {status}"
            )
        release = weakref.finalize(self, _release, lib, rank, mapping, address)
        # Do not tear down mapped allocations before the engine at Python exit.
        release.atexit = False
        alias = ct.c_void_p()
        status = lib.hipHostGetDevicePointer(ct.byref(alias), address, 0)
        if status or not alias.value:
            release()
            raise RuntimeError(
                f"hipHostGetDevicePointer failed for rank {rank}: {status}"
            )
        self.mapped_device_ptr = alias.value
