import os
import sys
import subprocess

_READ = """
import os, sys, ctypes
from coc_vision.utils.priority import lower_priority
lower_priority()
if sys.platform == "win32":
    kernel32 = ctypes.WinDLL("kernel32")
    kernel32.GetCurrentProcess.restype = ctypes.c_void_p
    print(kernel32.GetPriorityClass(ctypes.c_void_p(kernel32.GetCurrentProcess())))
else:
    print(os.getpriority(os.PRIO_PROCESS, 0))
"""


def test_a_process_runs_below_normal_priority_after_lowering_it() -> None:
    """Below normal on Windows, ten steps nicer elsewhere; checked in a child so the test run keeps its own priority."""
    out = subprocess.run(  # noqa: S603
        [sys.executable, "-c", _READ], capture_output=True, text=True, check=True
    ).stdout.strip()
    if sys.platform == "win32":
        assert int(out) == 0x4000
    else:
        assert int(out) == min(os.getpriority(os.PRIO_PROCESS, 0) + 10, 19)
