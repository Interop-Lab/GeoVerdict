"""Aggregate LLM token usage across one workflow invocation.

Nested calls should use ``merge_with_graph_config`` so callbacks registered
on the parent LangGraph run remain visible to child nodes.
"""

from __future__ import annotations

import threading
from typing import Any, Dict, Mapping, Optional

from langchain_core.callbacks import BaseCallbackHandler
from langchain_core.messages import AIMessage
from langchain_core.outputs import ChatGeneration, LLMResult
from langchain_core.runnables import RunnableConfig

try:
    from langchain_core.messages.ai import add_usage
except ImportError:
    add_usage = None  # type: ignore[misc, assignment]


def merge_with_graph_config(local: Optional[Mapping[str, Any]] = None) -> RunnableConfig:
    """Merge local node settings with the active LangGraph config."""
    from langchain_core.runnables.config import merge_configs

    local_cfg: RunnableConfig = dict(local or {})
    try:
        from langgraph.config import get_config as lg_get_config

        return merge_configs(lg_get_config(), local_cfg)
    except Exception:
        return merge_configs(None, local_cfg)


class WorkflowTokenUsageCallbackHandler(BaseCallbackHandler):
    """
    Aggregate ``usage_metadata`` by model name.

    Missing model names are grouped under ``"unknown"`` instead of being
    dropped silently.
    """

    def __init__(self) -> None:
        super().__init__()
        self._lock = threading.Lock()
        self.usage_metadata: Dict[str, Dict[str, Any]] = {}

    def on_llm_end(self, response: LLMResult, **kwargs: Any) -> None:
        try:
            generation = response.generations[0][0]
        except IndexError:
            generation = None

        if not isinstance(generation, ChatGeneration):
            return

        message = generation.message
        if not isinstance(message, AIMessage):
            return

        usage_metadata = getattr(message, "usage_metadata", None)
        if not usage_metadata:
            return

        rm = getattr(message, "response_metadata", None) or {}
        model_name = (
            rm.get("model_name")
            or rm.get("model")
            or getattr(message, "name", None)
            or "unknown"
        )

        with self._lock:
            if model_name not in self.usage_metadata:
                self.usage_metadata[model_name] = dict(usage_metadata)
            elif add_usage is not None:
                self.usage_metadata[model_name] = add_usage(
                    self.usage_metadata[model_name], usage_metadata
                )
            else:
                prev = self.usage_metadata[model_name]
                self.usage_metadata[model_name] = _merge_usage_dicts(prev, usage_metadata)


def _merge_usage_dicts(
    a: Dict[str, Any], b: Mapping[str, Any]
) -> Dict[str, Any]:
    out: Dict[str, Any] = dict(a)
    for k, v in b.items():
        if isinstance(v, dict) and isinstance(out.get(k), dict):
            out[k] = _merge_usage_dicts(out[k], v)  # type: ignore[arg-type]
        elif isinstance(v, (int, float)) and isinstance(out.get(k), (int, float)):
            out[k] = out[k] + v
        else:
            out[k] = v
    return out


def usage_handler_to_report(handler: WorkflowTokenUsageCallbackHandler) -> Dict[str, Any]:
    """Convert accumulated usage into a JSON-serializable report."""
    by_model = {k: dict(v) for k, v in handler.usage_metadata.items()}
    totals = {"input_tokens": 0, "output_tokens": 0, "total_tokens": 0}
    for row in by_model.values():
        totals["input_tokens"] += int(row.get("input_tokens") or 0)
        totals["output_tokens"] += int(row.get("output_tokens") or 0)
        totals["total_tokens"] += int(row.get("total_tokens") or 0)
    return {"by_model": by_model, "totals": totals}


def log_token_usage_report(logger: Any, report: Mapping[str, Any]) -> None:
    """Log the aggregate usage totals."""
    totals = report.get("totals") or {}
    logger.info(
        "[TokenUsage] cumulative: input=%s, output=%s, total=%s (models: %s)",
        totals.get("input_tokens", 0),
        totals.get("output_tokens", 0),
        totals.get("total_tokens", 0),
        ", ".join(report.get("by_model", {}).keys()) or "(none)",
    )


__all__ = [
    "WorkflowTokenUsageCallbackHandler",
    "merge_with_graph_config",
    "usage_handler_to_report",
    "log_token_usage_report",
]
