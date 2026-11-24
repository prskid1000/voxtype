"""Keep a loaded CPU model's weights in RAM (Windows VirtualLock), like llama.cpp's --mlock.

An idle model's pages get trimmed from the worker's working set even with tens of GB free, and since
the weights live in private memory (converted to float32 on load) every trimmed page is written to
pagefile.sys: ~1.5-2 GB of SSD writes per idle stretch, measured 2026-11-23/24. Locked pages are never
trimmed or written out. Applied only to CPU models, only while loaded, and only when at least
MIN_FREE_GB of RAM is still available after locking, so it never squeezes other programs.
"""
from __future__ import annotations

import ctypes
import logging
import os
from ctypes import wintypes

log = logging.getLogger(__name__)

MIN_FREE_GB = 8          # leave at least this much RAM available after locking
_MARGIN = 256 << 20      # working-set headroom on top of the locked bytes


def _k32():
    k32 = ctypes.WinDLL("kernel32", use_last_error=True)
    k32.GetCurrentProcess.restype = wintypes.HANDLE
    k32.GetProcessWorkingSetSize.argtypes = [wintypes.HANDLE, ctypes.POINTER(ctypes.c_size_t),
                                             ctypes.POINTER(ctypes.c_size_t)]
    k32.SetProcessWorkingSetSize.argtypes = [wintypes.HANDLE, ctypes.c_size_t, ctypes.c_size_t]
    k32.VirtualLock.argtypes = [ctypes.c_void_p, ctypes.c_size_t]
    k32.VirtualUnlock.argtypes = [ctypes.c_void_p, ctypes.c_size_t]
    return k32


def enabled() -> bool:
    return os.name == "nt" and os.environ.get("VOXTYPE_LOCK_MEMORY", "1") != "0"


class _MemStatus(ctypes.Structure):
    _fields_ = [("dwLength", wintypes.DWORD), ("dwMemoryLoad", wintypes.DWORD),
                ("ullTotalPhys", ctypes.c_uint64), ("ullAvailPhys", ctypes.c_uint64),
                ("ullTotalPageFile", ctypes.c_uint64), ("ullAvailPageFile", ctypes.c_uint64),
                ("ullTotalVirtual", ctypes.c_uint64), ("ullAvailVirtual", ctypes.c_uint64),
                ("ullAvailExtendedVirtual", ctypes.c_uint64)]


def _available_bytes() -> int:
    st = _MemStatus()
    st.dwLength = ctypes.sizeof(st)
    ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(st))
    return int(st.ullAvailPhys)


def find_modules(obj, depth: int = 3) -> list:
    """torch.nn.Modules reachable from a backend object: its attributes, list/dict items, nested
    objects up to `depth` levels (KPipeline.model, a transformers pipeline's .model, ...)."""
    import torch
    found: list = []
    seen: set[int] = set()

    def walk(o, d: int) -> None:
        if o is None or id(o) in seen or d < 0:
            return
        seen.add(id(o))
        if isinstance(o, torch.nn.Module):
            found.append(o)
            return
        if isinstance(o, (str, bytes, int, float, bool, torch.Tensor)):
            return
        if isinstance(o, dict):
            items = list(o.values())
        elif isinstance(o, (list, tuple, set)):
            items = list(o)
        else:
            items = list(getattr(o, "__dict__", {}).values())
        for v in items:
            walk(v, d - 1)

    walk(obj, depth)
    return found


def _regions(modules) -> list[tuple[int, int]]:
    """(address, bytes) of every distinct CPU storage behind the modules' parameters and buffers."""
    seen: dict[int, int] = {}
    tensors = [t for m in modules for t in list(m.parameters()) + list(m.buffers())]
    for t in tensors:
        if t.device.type != "cpu":
            continue
        s = t.untyped_storage()
        ptr, n = s.data_ptr(), s.nbytes()
        if ptr and n and seen.get(ptr, 0) < n:
            seen[ptr] = n
    return sorted(seen.items())


class Lock:
    """Locked regions of one model; release() undoes it (call before the model is freed)."""

    def __init__(self) -> None:
        self.regions: list[tuple[int, int]] = []
        self.bytes = 0
        self._raised = 0

    def release(self) -> None:
        if not self.regions:
            return
        k32 = _k32()
        for addr, n in self.regions:
            k32.VirtualUnlock(addr, n)
        _adjust_working_set(-self._raised)
        log.info("mem lock: released %.2f GiB", self.bytes / (1 << 30))
        self.regions, self.bytes, self._raised = [], 0, 0


def _adjust_working_set(delta: int) -> bool:
    k32 = _k32()
    h = k32.GetCurrentProcess()
    lo, hi = ctypes.c_size_t(), ctypes.c_size_t()
    if not k32.GetProcessWorkingSetSize(h, ctypes.byref(lo), ctypes.byref(hi)):
        return False
    new_lo = max(lo.value + delta, 1 << 20)
    new_hi = max(hi.value + delta, new_lo + (1 << 20))
    return bool(k32.SetProcessWorkingSetSize(h, new_lo, new_hi))


def lock_backend(backend) -> Lock:
    """Lock the CPU weights of every model in a loaded backend in RAM. Never raises; returns an empty
    Lock when disabled, skipped (GPU model, too little RAM free) or failed."""
    lk = Lock()
    if not enabled() or backend is None:
        return lk
    try:
        regions = _regions(find_modules(backend))
        total = sum(n for _, n in regions)
        if not total:
            return lk
        avail = _available_bytes()
        if avail - total < MIN_FREE_GB << 30:
            log.info("mem lock: skipped, %.1f GiB of weights would leave %.1f GiB free (< %d)",
                     total / (1 << 30), (avail - total) / (1 << 30), MIN_FREE_GB)
            return lk
        raise_by = total + _MARGIN
        if not _adjust_working_set(raise_by):
            log.warning("mem lock: cannot raise the working set (error %d)", ctypes.get_last_error())
            return lk
        lk._raised = raise_by
        k32 = _k32()
        for addr, n in regions:
            if k32.VirtualLock(addr, n):
                lk.regions.append((addr, n))
                lk.bytes += n
        failed = len(regions) - len(lk.regions)
        log.info("mem lock: %.2f GiB of weights locked in RAM (%d regions%s)", lk.bytes / (1 << 30),
                 len(lk.regions), f", {failed} failed" if failed else "")
    except Exception as exc:  # noqa: BLE001 - locking is an optimisation, never a load failure
        log.warning("mem lock: failed (%s)", exc)
        lk.release()
    return lk
