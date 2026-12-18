"""Process-global LLM request latency collector for the benchmark dashboard.

Every model call routed through ``DynamicLoadBalancedChat`` (the shared
``langchain_llm`` / ``langchain_vl_llm``) is timed here and aggregated into
hourly buckets (on-the-hour). The dashboard reads :func:`series` to plot a
line chart of average per-request latency — one point per hour, spanning
from backend startup to now.
"""
import threading
import time

_lock = threading.Lock()

# Pinned to the backend's actual startup time by ``mark_startup()``; falls
# back to import time so the series is still usable before the server boots.
_start_time: float = time.time()

# hour-floor unix timestamp -> {"count": int, "total": float, "errors": int}
_buckets: dict = {}


def mark_startup() -> None:
    """Pin the series origin to the server's actual startup moment."""
    global _start_time
    _start_time = time.time()


def record(elapsed_sec: float, ok: bool = True) -> None:
    """Record one LLM request round-trip (seconds) into its hour bucket."""
    if elapsed_sec is None or elapsed_sec < 0:
        return
    hour = (int(time.time()) // 3600) * 3600
    with _lock:
        b = _buckets.get(hour)
        if b is None:
            b = {"count": 0, "total": 0.0, "errors": 0}
            _buckets[hour] = b
        b["count"] += 1
        b["total"] += float(elapsed_sec)
        if not ok:
            b["errors"] += 1


def series() -> list:
    """Hourly latency buckets from the startup hour to the current hour.

    Returns one entry per hour (inclusive) so the chart's X axis spans the
    full uptime. Hours with no requests have ``count`` 0 and ``avg_sec`` 0
    (rendered as a gap, not a zero-latency spike).
    """
    cur_hour = (int(time.time()) // 3600) * 3600
    start = (int(_start_time) // 3600) * 3600
    out = []
    with _lock:
        h = start
        while h <= cur_hour:
            b = _buckets.get(h)
            count = b["count"] if b else 0
            out.append({
                "ts": h,
                "label": time.strftime("%m-%d %H:00", time.localtime(h)),
                "count": count,
                "avg_sec": round(b["total"] / count, 2) if count else 0.0,
                "errors": b["errors"] if b else 0,
            })
            h += 3600
    return out
