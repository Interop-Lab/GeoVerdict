"""Small client for the optional local inference service.

When ``OSINT_INFERENCE_URL`` is set, tools can use HTTP inference endpoints;
otherwise callers retain their local implementation.
"""
import os
import time
from typing import Any, Dict

import httpx

_DEFAULT_TIMEOUT = float(os.getenv("OSINT_INFERENCE_TIMEOUT", "300"))


def is_rpc_enabled() -> bool:
    """Return whether the optional inference-service URL is configured."""
    return bool(os.getenv("OSINT_INFERENCE_URL"))


def _base_url() -> str:
    return os.getenv("OSINT_INFERENCE_URL", "").rstrip("/")


def rpc_call(endpoint: str, payload: Dict[str, Any]) -> Any:
    """POST a JSON payload and return the decoded response.

    The synchronous call matches the existing tool API and retries transient
    failures with a short exponential backoff.
    """
    url = _base_url() + endpoint
    last_exc: Exception | None = None
    for attempt in range(3):
        try:
            resp = httpx.post(url, json=payload, timeout=_DEFAULT_TIMEOUT)
            resp.raise_for_status()
            return resp.json()
        except Exception as e:
            last_exc = e
            if attempt < 2:
                time.sleep(0.5 * (2 ** attempt))
    raise RuntimeError(
        f"inference RPC {endpoint} failed after 3 attempts: {last_exc}"
    )
