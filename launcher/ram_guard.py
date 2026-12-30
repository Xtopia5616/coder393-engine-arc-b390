"""Physical RAM policy for the Windows server."""

import ctypes
from ctypes import wintypes
from contextlib import contextmanager
import sys


STOP_MIB = 256


class MemoryStatus(ctypes.Structure):
    # MEMORYSTATUSEX has two DWORDs followed by seven DWORDLONGs.
    _fields_ = [
        ("length", wintypes.DWORD),
        ("load", wintypes.DWORD),
        ("total_physical", ctypes.c_ulonglong),
        ("available_physical", ctypes.c_ulonglong),
        ("remaining_fields", ctypes.c_ulonglong * 5),
    ]


class MemoryGuard:
    def __init__(self):
        self.warned = False

    def check(self, available_mib: int, low: bool) -> float:
        """Return seconds until the next sample, or raise below the RAM floor."""
        if available_mib < STOP_MIB:
            raise MemoryError(f"Stopping at {available_mib} MiB available physical RAM")
        if low and not self.warned:
            print(f"Windows low-memory warning, {available_mib} MiB available", file=sys.stderr)
        self.warned = low
        return 0.05 if low or available_mib < 1024 else 0.2


@contextmanager
def monitor(*, stats=None):
    """Open the Windows low-memory notification handle only during a real run."""
    kernel = ctypes.WinDLL("kernel32", use_last_error=True)
    kernel.CreateMemoryResourceNotification.argtypes = [ctypes.c_int]
    kernel.CreateMemoryResourceNotification.restype = wintypes.HANDLE
    kernel.QueryMemoryResourceNotification.argtypes = [wintypes.HANDLE, ctypes.POINTER(wintypes.BOOL)]
    kernel.GlobalMemoryStatusEx.argtypes = [ctypes.POINTER(MemoryStatus)]
    kernel.CloseHandle.argtypes = [wintypes.HANDLE]

    guard = MemoryGuard()
    status = MemoryStatus(length=ctypes.sizeof(MemoryStatus))
    low = wintypes.BOOL()
    handle = kernel.CreateMemoryResourceNotification(0)  # LowMemoryResourceNotification
    if not handle:
        raise ctypes.WinError(ctypes.get_last_error())

    def sample() -> float:
        if not kernel.GlobalMemoryStatusEx(ctypes.byref(status)):
            raise ctypes.WinError(ctypes.get_last_error())
        if not kernel.QueryMemoryResourceNotification(handle, ctypes.byref(low)):
            raise ctypes.WinError(ctypes.get_last_error())
        free = status.available_physical >> 20
        if stats is not None:
            stats["min_free_mib"] = min(free, stats.get("min_free_mib", free))
        return guard.check(free, bool(low.value))

    try:
        yield sample
    finally:
        kernel.CloseHandle(handle)
