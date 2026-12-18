"""Timeout-aware lock helper for model calls.

Callers that cannot acquire the lock receive a typed error and can decide
whether the surrounding run should be retried.
"""
from __future__ import annotations

from contextlib import contextmanager
from threading import Lock


class ModelLockTimeoutError(RuntimeError):
    """Raised when a model lock cannot be acquired before the deadline."""


@contextmanager
def acquired_with_timeout(lock: Lock, timeout: float, label: str):
    """Acquire a lock with a deadline and always release it on exit."""
    acquired = lock.acquire(timeout=timeout)
    if not acquired:
        raise ModelLockTimeoutError(
            f"{label}: could not acquire model lock within {timeout:.0f}s "
            "(another task may be stuck in inference); failing this call so the run can retry"
        )
    try:
        yield
    finally:
        lock.release()
