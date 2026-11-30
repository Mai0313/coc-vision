"""Run a process below normal priority, so the PC it shares stays usable."""

from __future__ import annotations

import os
import sys
import ctypes

_BELOW_NORMAL_PRIORITY_CLASS = 0x4000


def lower_priority(_worker_id: int = 0) -> None:
    """Run the calling process, and the processes it starts afterwards, below normal priority; also a `worker_init_fn` for loader workers.

    Raises:
        OSError: If Windows refuses the change.
    """
    if sys.platform == "win32":
        kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)
        # The handle is pointer-sized; returned as ctypes' default int it is cut to 32 bits and rejected.
        kernel32.GetCurrentProcess.restype = ctypes.c_void_p
        handle = ctypes.c_void_p(kernel32.GetCurrentProcess())
        if not kernel32.SetPriorityClass(handle, _BELOW_NORMAL_PRIORITY_CLASS):
            raise ctypes.WinError(ctypes.get_last_error())
    else:
        os.nice(10)
