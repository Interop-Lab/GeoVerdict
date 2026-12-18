"""Offline inspector for saved OSINT agent result JSON."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict


def inspect_result_file(path: str | Path) -> Dict[str, Any]:
    return inspect_result(json.loads(Path(path).read_text(encoding="utf-8")))


def inspect_result(result: Dict[str, Any]) -> Dict[str, Any]:
    results = result.get("results") or {}
    trajectory = list(results.get("agent_trajectory") or [])
    history = (results.get("agent_history") or {}).get("history") or []
    worker_steps = [
        h for h in history if h.get("message_type") == "worker_observation"
    ]
    return {
        "image_id": result.get("IMG_ID"),
        "pipeline": (result.get("metadata") or {}).get("pipeline"),
        "rounds": len(trajectory),
        "actions": [_action_summary(step) for step in trajectory],
        "worker_steps": [_worker_summary(step) for step in worker_steps],
        "final_location": results.get("final_location"),
        "agent_review": results.get("agent_review"),
        "open_issues_final": (results.get("graph_snapshot") or {}).get("open_issues") or [],
    }


def _action_summary(step: Dict[str, Any]) -> Dict[str, Any]:
    action = step.get("action") or {}
    return {
        "round": step.get("round"),
        "route_action": action.get("route_action"),
        "issue_key": action.get("issue_key"),
        "issue_type": action.get("issue_type"),
        "strategy": action.get("strategy"),
        "source": action.get("source"),
    }


def _worker_summary(step: Dict[str, Any]) -> Dict[str, Any]:
    content = step.get("content") or {}
    delta = content.get("graph_delta") or {}
    return {
        "round": step.get("round"),
        "worker": content.get("worker"),
        "applied_ops": content.get("applied_ops"),
        "effective_progress": delta.get("effective_progress"),
        "delta_reason": delta.get("reason"),
        "validation_ok": content.get("validation_ok"),
    }
