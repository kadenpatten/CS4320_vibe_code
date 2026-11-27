"""
Keep Windows from sleeping while a long job runs.

    with keep_awake():
        ...long simulation...

Uses SetThreadExecutionState, which only asks Windows not to sleep while
this process runs; no settings change, and the request ends when the
block exits (or the process does). It does not override closing a
laptop lid. On other systems it does nothing.
"""

import contextlib
import sys

_ES_CONTINUOUS = 0x80000000
_ES_SYSTEM_REQUIRED = 0x00000001


@contextlib.contextmanager
def keep_awake():
    if sys.platform != "win32":
        yield
        return

    import ctypes

    kernel32 = ctypes.windll.kernel32
    kernel32.SetThreadExecutionState(_ES_CONTINUOUS | _ES_SYSTEM_REQUIRED)

    try:
        yield
    finally:
        kernel32.SetThreadExecutionState(_ES_CONTINUOUS)
