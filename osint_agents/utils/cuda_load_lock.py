"""Cross-process lock used while loading inference models.

The lock prevents simultaneous model initialization and times out through
``OSINT_CUDA_LOCK_TIMEOUT`` so a waiting run can fail and be retried.
"""
import os
import sys
import tempfile
import time
from contextlib import contextmanager

_LOCK_PATH = os.path.join(tempfile.gettempdir(), "osint_cuda_load.lock")
_LOCK_TIMEOUT = float(os.getenv("OSINT_CUDA_LOCK_TIMEOUT", "600"))


@contextmanager
def cuda_load_lock():
    """Acquire the cross-process lock until released or timed out."""
    fd = os.open(_LOCK_PATH, os.O_RDWR | os.O_CREAT, 0o644)
    acquired = False
    try:
        deadline = time.monotonic() + _LOCK_TIMEOUT
        while True:
            try:
                if sys.platform == "win32":
                    import msvcrt
                    msvcrt.locking(fd, msvcrt.LK_NBLCK, 1)
                else:
                    import fcntl
                    fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
                acquired = True
                break
            except OSError:
                if time.monotonic() > deadline:
                    raise TimeoutError(
                        f"cuda_load_lock timed out after {_LOCK_TIMEOUT:.0f}s "
                        "(another worker may be stuck in CUDA model loading)"
                    )
                time.sleep(0.5)
        yield
    finally:
        if acquired:
            try:
                if sys.platform == "win32":
                    import msvcrt
                    msvcrt.locking(fd, msvcrt.LK_UNLCK, 1)
            except OSError:
                pass
        try:
            os.close(fd)
        except OSError:
            pass
