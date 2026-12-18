"""SWE-agent-style hook points for CSG subject-agent runs."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Dict, List, Protocol


class AbstractAgentHook(Protocol):
    def on_run_start(self, state: Dict[str, Any]) -> None: ...
    def on_observation(self, **payload: Any) -> None: ...
    def on_action(self, **payload: Any) -> None: ...
    def on_worker_done(self, **payload: Any) -> None: ...
    def on_run_done(self, state: Dict[str, Any], result: Dict[str, Any]) -> None: ...


@dataclass
class EventLogHook:
    """In-memory audit log; mirrors SWE-agent hooks without external deps."""

    events: List[Dict[str, Any]] = field(default_factory=list)

    def _add(self, event: str, payload: Dict[str, Any]) -> None:
        self.events.append({"seq": len(self.events) + 1, "event": event, "payload": _jsonable(payload)})

    def on_run_start(self, state: Dict[str, Any]) -> None:
        self._add("run_start", {"IMG_ID": state.get("IMG_ID"), "image_path": state.get("image_path")})

    def on_observation(self, **payload: Any) -> None:
        self._add("observation", payload)

    def on_action(self, **payload: Any) -> None:
        self._add("action", payload)

    def on_worker_done(self, **payload: Any) -> None:
        self._add("worker_done", payload)

    def on_run_done(self, state: Dict[str, Any], result: Dict[str, Any]) -> None:
        self._add("run_done", {"final_location": state.get("final_location"), **result})

    def to_dict(self) -> Dict[str, Any]:
        return {"events": self.events}


@dataclass
class CombinedAgentHook:
    hooks: List[AbstractAgentHook] = field(default_factory=list)

    def add_hook(self, hook: AbstractAgentHook) -> None:
        self.hooks.append(hook)

    def on_run_start(self, state: Dict[str, Any]) -> None:
        for hook in self.hooks:
            hook.on_run_start(state)

    def on_observation(self, **payload: Any) -> None:
        for hook in self.hooks:
            hook.on_observation(**payload)

    def on_action(self, **payload: Any) -> None:
        for hook in self.hooks:
            hook.on_action(**payload)

    def on_worker_done(self, **payload: Any) -> None:
        for hook in self.hooks:
            hook.on_worker_done(**payload)

    def on_run_done(self, state: Dict[str, Any], result: Dict[str, Any]) -> None:
        for hook in self.hooks:
            hook.on_run_done(state, result)


def _jsonable(value: Any) -> Any:
    import json

    try:
        return json.loads(json.dumps(value, ensure_ascii=False, default=str))
    except Exception:
        return str(value)
