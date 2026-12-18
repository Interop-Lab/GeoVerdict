"""Shared HTTP client and optional prompt logger for the local LLM proxy."""

from __future__ import annotations

import copy
import json
import os
from datetime import datetime
from pathlib import Path

import httpx


UPSTREAM_URL = os.getenv("OPENAI_BASE_URL", "")
LOG_DIR = Path(__file__).resolve().parent / "prompt_logs"
ENABLE_LOGGING = False

client = httpx.AsyncClient(
    timeout=httpx.Timeout(
        connect=10.0,
        read=float(os.environ.get("PROMPT_PROXY_READ_TIMEOUT", "900")),
        write=30.0,
        pool=30.0,
    )
)


def log_prompt(payload: dict) -> None:
    """Write a readable request record when prompt logging is enabled."""
    if not ENABLE_LOGGING:
        return

    LOG_DIR.mkdir(parents=True, exist_ok=True)
    now = datetime.now()
    path = LOG_DIR / f"prompt_{now.strftime('%Y%m%d_%H%M%S_%f')}.txt"
    lines = [
        "=" * 80,
        f"Timestamp: {now.isoformat()}",
        f"Model: {payload.get('model', 'unknown')}",
        f"Temperature: {payload.get('temperature', 'unknown')}",
        f"Extra Body: {payload.get('extra_body', {})}",
        "=" * 80,
        "",
    ]

    for index, message in enumerate(payload.get("messages", []), start=1):
        role = message.get("role", "unknown")
        content = message.get("content", "")
        lines.append(f"--- Message #{index} ({role.upper()}) ---")
        if isinstance(content, str):
            lines.append(content)
        elif isinstance(content, list):
            for part in content:
                if not isinstance(part, dict):
                    lines.append(str(part))
                elif part.get("type") == "text":
                    lines.append(part.get("text", ""))
                elif part.get("type") == "image_url":
                    image_url = part.get("image_url", {}).get("url", "")
                    if image_url.startswith("data:image"):
                        prefix = image_url.split(",", 1)[0]
                        lines.append(
                            f"[IMAGE: {prefix}, base64 length: "
                            f"{max(0, len(image_url) - len(prefix) - 1)} chars]"
                        )
                    else:
                        lines.append(f"[IMAGE URL: {image_url}]")
                else:
                    lines.append(f"[{part.get('type', 'unknown').upper()} PART: {part}]")
        else:
            lines.append(str(content))
        lines.append("")

    payload_copy = copy.deepcopy(payload)
    for message in payload_copy.get("messages", []):
        content = message.get("content")
        if not isinstance(content, list):
            continue
        for part in content:
            if not isinstance(part, dict) or part.get("type") != "image_url":
                continue
            image = part.get("image_url", {})
            image_url = image.get("url", "")
            if image_url.startswith("data:image"):
                image["url"] = f"{image_url.split(',', 1)[0]},base64...[TRUNCATED]"

    lines.extend(
        [
            "=" * 80,
            "Raw JSON Payload (truncated base64):",
            json.dumps(payload_copy, indent=2, ensure_ascii=False),
        ]
    )
    path.write_text("\n".join(lines), encoding="utf-8")
