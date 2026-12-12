"""Windows only: stop the OS treating this process as background work.

On hybrid Intel CPUs (P-cores and E-cores) a console Python can be throttled and moved to
efficiency cores, which made every GPU call about 3x slower in our tests. This turns off
power throttling for the process, raises its priority and keeps it on the performance cores.
Nothing is installed and nothing outlives the process.
"""
import ctypes
import os
import sys


def boost(p_core_mask=0xFFF):
    if sys.platform != "win32":
        return
    k32 = ctypes.WinDLL("kernel32", use_last_error=True)
    # Keep the machine from idle-sleeping while this process is alive (ends with the process).
    k32.SetThreadExecutionState(ctypes.c_uint(0x80000000 | 0x00000001))
    k32.GetCurrentProcess.restype = ctypes.c_void_p
    proc = ctypes.c_void_p(k32.GetCurrentProcess())

    class Throttle(ctypes.Structure):
        _fields_ = [("Version", ctypes.c_ulong), ("ControlMask", ctypes.c_ulong), ("StateMask", ctypes.c_ulong)]

    # ProcessPowerThrottling = 4; control EXECUTION_SPEED (1) and IGNORE_TIMER_RESOLUTION (4), state off.
    t = Throttle(1, 1 | 4, 0)
    ok = [bool(k32.SetProcessInformation(proc, 4, ctypes.byref(t), ctypes.sizeof(t))),
          bool(k32.SetPriorityClass(proc, 0x80))]  # HIGH_PRIORITY_CLASS
    mask = p_core_mask & ((1 << os.cpu_count()) - 1)
    if mask:
        ok.append(bool(k32.SetProcessAffinityMask(proc, ctypes.c_size_t(mask))))
    return all(ok)
