"""
Async LLM invoke with global concurrency limit and retry on rate limits / transient errors.
"""

from __future__ import annotations

import asyncio
import os
import time
import weakref
from typing import Any, Optional

from osint_agents.utils.logger import get_logger

logger = get_logger(__name__)

_LLM_MAX_CONCURRENT = max(1, int(os.environ.get("OSINT_LLM_MAX_CONCURRENT", "2")))
_LLM_RETRY_MAX = max(1, int(os.environ.get("OSINT_LLM_RETRY_MAX", "6")))
_LLM_RETRY_BASE_SEC = float(os.environ.get("OSINT_LLM_RETRY_BASE_SEC", "2"))
# Hard timeout for one ainvoke call. Streaming stalls become TimeoutError and
# use the normal retry path instead of blocking a task indefinitely.
_LLM_CALL_TIMEOUT = float(os.environ.get("OSINT_LLM_CALL_TIMEOUT", "900"))

_semaphores_by_loop = weakref.WeakKeyDictionary()


def _get_llm_semaphore() -> asyncio.Semaphore:
    loop = asyncio.get_running_loop()
    if loop not in _semaphores_by_loop:
        _semaphores_by_loop[loop] = asyncio.Semaphore(_LLM_MAX_CONCURRENT)
    return _semaphores_by_loop[loop]


def is_retryable_llm_error(exception: BaseException) -> bool:
    """Whether the error is transient (network, 429, 5xx)."""
    # asyncio.wait_for timeout is treated as transient.
    if isinstance(exception, asyncio.TimeoutError):
        return True
    status = getattr(exception, "status_code", None)
    msg = str(exception).lower()

    # Non-retryable 4xx errors should fail fast.
    if status in (400, 401, 403, 404, 413, 422):
        return False
    if "413" in msg or "payload too large" in msg or "request entity too large" in msg:
        return False

    from osint_agents.utils.models import _is_retryable_error

    if _is_retryable_error(exception):  # type: ignore[arg-type]
        return True

    exception_type_name = type(exception).__name__
    if exception_type_name in (
        "RateLimitError",
        "APIStatusError",
        "InternalServerError",
        "ServiceUnavailableError",
    ):
        return True

    if "429" in msg or "rate limit" in msg or "too many requests" in msg:
        return True
    if any(code in msg for code in ("502", "503", "504")):
        return True

    if status in (429, 502, 503, 504):
        return True

    return False


async def ainvoke_with_retry(
    runnable: Any,
    input: Any,
    *,
    config: Optional[Any] = None,
    label: str = "llm",
) -> Any:
    """
    Run runnable.ainvoke under a process-wide semaphore with exponential backoff.
    """
    last_exc: Optional[BaseException] = None
    total_start = time.perf_counter()
    sem = _get_llm_semaphore()
    async with sem:
        for attempt in range(_LLM_RETRY_MAX):
            attempt_start = time.perf_counter()
            logger.info(
                "[%s] ainvoke start (attempt %s/%s)",
                label,
                attempt + 1,
                _LLM_RETRY_MAX,
            )
            try:
                if config is not None:
                    coro = runnable.ainvoke(input, config=config)
                else:
                    coro = runnable.ainvoke(input)
                # Force stalled streams into the retry path.
                result = await asyncio.wait_for(coro, timeout=_LLM_CALL_TIMEOUT)
                logger.info(
                    "[%s] ainvoke done in %.2fs (attempt %s/%s)",
                    label,
                    time.perf_counter() - attempt_start,
                    attempt + 1,
                    _LLM_RETRY_MAX,
                )
                return result
            except Exception as e:
                last_exc = e
                attempt_elapsed = time.perf_counter() - attempt_start
                if not is_retryable_llm_error(e) or attempt >= _LLM_RETRY_MAX - 1:
                    logger.error(
                        "[%s] ainvoke FAILED after %s attempts (%.2fs total): %s",
                        label,
                        _LLM_RETRY_MAX,
                        time.perf_counter() - total_start,
                        type(e).__name__,
                    )
                    raise
                wait = min(60.0, _LLM_RETRY_BASE_SEC * (2**attempt))
                logger.warning(
                    "[%s] attempt %s/%s failed in %.2fs (%s), retry in %.1fs",
                    label,
                    attempt + 1,
                    _LLM_RETRY_MAX,
                    attempt_elapsed,
                    type(e).__name__,
                    wait,
                )
                await asyncio.sleep(wait)
    if last_exc is not None:
        raise last_exc
    raise RuntimeError(f"{label}: ainvoke_with_retry ended without result")
