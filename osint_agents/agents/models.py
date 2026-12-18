"""Small model abstraction layer for agent/worker invocations."""

from __future__ import annotations

import time
from dataclasses import asdict, dataclass, field
from typing import Any, Dict, List, Optional


@dataclass
class ModelInvocationRecord:
    label: str
    started_at: float
    elapsed_sec: float
    ok: bool
    error: str = ""
    metadata: Dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


@dataclass
class ModelStats:
    invocations: List[ModelInvocationRecord] = field(default_factory=list)

    def add(self, record: ModelInvocationRecord) -> None:
        self.invocations.append(record)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "count": len(self.invocations),
            "errors": sum(1 for r in self.invocations if not r.ok),
            "elapsed_sec": round(sum(r.elapsed_sec for r in self.invocations), 3),
            "invocations": [r.to_dict() for r in self.invocations],
        }


class AgentModelAdapter:
    """Thin wrapper around existing LangChain invocation helpers."""

    def __init__(self, model: Any, *, stats: Optional[ModelStats] = None) -> None:
        self.model = model
        self.stats = stats or ModelStats()

    async def ainvoke(self, messages: Any, *, label: str, config: Optional[Dict[str, Any]] = None) -> Any:
        from osint_agents.utils.llm_invoke import ainvoke_with_retry

        started = time.time()
        try:
            result = await ainvoke_with_retry(self.model, messages, config=config or {}, label=label)
            self.stats.add(
                ModelInvocationRecord(
                    label=label,
                    started_at=started,
                    elapsed_sec=time.time() - started,
                    ok=True,
                )
            )
            return result
        except Exception as exc:
            self.stats.add(
                ModelInvocationRecord(
                    label=label,
                    started_at=started,
                    elapsed_sec=time.time() - started,
                    ok=False,
                    error=str(exc),
                )
            )
            raise
