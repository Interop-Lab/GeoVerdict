"""SWE-agent-style history and history processors for the CSG subject agent."""

from __future__ import annotations

import copy
import re
from dataclasses import dataclass, field, asdict
from typing import Any, Dict, List, Protocol


HistoryItem = Dict[str, Any]
History = List[HistoryItem]


class HistoryProcessor(Protocol):
    def __call__(self, history: History) -> History:
        ...


@dataclass
class DefaultHistoryProcessor:
    """Pass-through processor, equivalent to SWE-agent's default."""

    type: str = "default"

    def __call__(self, history: History) -> History:
        return list(history)


@dataclass
class LastNObservations:
    """Elide old environment observations while preserving actions and setup."""

    n: int = 5
    type: str = "last_n_observations"
    always_remove_output_for_tags: set[str] = field(default_factory=lambda: {"remove_output"})
    always_keep_output_for_tags: set[str] = field(default_factory=lambda: {"keep_output"})

    def __call__(self, history: History) -> History:
        observation_indices = [
            idx
            for idx, item in enumerate(history)
            if item.get("message_type") in ("observation", "worker_observation")
            and not item.get("is_demo", False)
        ]
        keep = set(observation_indices[-self.n :])
        out: History = []
        for idx, item in enumerate(history):
            tags = set(item.get("tags") or [])
            if idx in keep or tags & self.always_keep_output_for_tags:
                out.append(item)
                continue
            if not tags & self.always_remove_output_for_tags and idx not in observation_indices:
                out.append(item)
                continue
            data = copy.deepcopy(item)
            data["content"] = _elision_text(data.get("content"))
            data["elided"] = True
            out.append(data)
        return out


@dataclass
class RemoveRegex:
    """Remove high-volume content from old history entries."""

    remove: List[str] = field(default_factory=lambda: [r"data:image/[^,]+,[A-Za-z0-9+/=]+"])
    keep_last: int = 3
    type: str = "remove_regex"

    def __call__(self, history: History) -> History:
        out: History = []
        for rev_idx, item in enumerate(reversed(history)):
            data = copy.deepcopy(item)
            if rev_idx >= self.keep_last:
                text = data.get("content")
                if isinstance(text, str):
                    for pattern in self.remove:
                        text = re.sub(pattern, "[removed]", text, flags=re.DOTALL)
                    data["content"] = text
            out.append(data)
        return list(reversed(out))


@dataclass
class CSGHistory:
    """Raw history plus processed model-facing messages."""

    processors: List[HistoryProcessor] = field(
        default_factory=lambda: [LastNObservations(n=5), RemoveRegex()]
    )
    history: History = field(default_factory=list)

    def append(
        self,
        *,
        role: str,
        content: Any,
        message_type: str,
        round: int = 0,
        tags: List[str] | None = None,
        **extra: Any,
    ) -> None:
        self.history.append(
            {
                "role": role,
                "content": content,
                "message_type": message_type,
                "round": round,
                "tags": list(tags or []),
                **extra,
            }
        )

    def processed(self) -> History:
        items = list(self.history)
        for processor in self.processors:
            items = processor(items)
        return items

    def brief(self, n: int = 8) -> History:
        return self.processed()[-n:]

    def to_dict(self) -> Dict[str, Any]:
        return {
            "history": self.history,
            "processed": self.processed(),
            "processors": [
                asdict(p) if hasattr(p, "__dataclass_fields__") else repr(p)
                for p in self.processors
            ],
        }


def _elision_text(content: Any) -> str:
    text = content if isinstance(content, str) else str(content)
    return f"Old environment output omitted ({len(text.splitlines())} lines, {len(text)} chars)."
