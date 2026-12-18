"""Append-only structured-text evidence state used by ablation two.

This module deliberately has no dependency on the CSG, graph engine, graph
adapters, or GraphEditOps.  The chronological context is the sole persistent
evidence view exposed to its supervisor.
"""

from __future__ import annotations

import json
import os
from dataclasses import asdict, dataclass, field
from typing import Any, Dict, List, Optional

from osint_agents.graph.messages import (
    ACTION_ASK_CRITIC,
    ACTION_ASK_SLICE,
    ACTION_FINALIZE,
    ACTION_GEO_BOOTSTRAP,
    ACTION_GEO_SYNTHESIS,
)
from osint_agents.utils.json_utils import make_json_safe, safe_json_loads_from_text
from osint_agents.utils.llm_invoke import ainvoke_with_retry


CHRONOLOGICAL_ACTIONS = {
    ACTION_GEO_BOOTSTRAP,
    ACTION_ASK_SLICE,
    ACTION_GEO_SYNTHESIS,
    ACTION_ASK_CRITIC,
    ACTION_FINALIZE,
}

_CONTEXT_OVERFLOW_MARKERS = (
    "context length",
    "context window",
    "maximum context",
    "max context",
    "too many tokens",
    "token limit",
    "prompt is too long",
    "input is too long",
    "request too large",
)

_OMIT_PAYLOAD_KEYS = {
    "raw_response",
    "messages",
    "message_transcript",
    "transcript",
    "tool_transcript",
    "agent_scratchpad",
}


def _normalize_payload(value: Any) -> Any:
    """Make worker output deterministic and remove verbose transport chatter."""
    value = make_json_safe(value)
    if isinstance(value, dict):
        return {
            str(key): _normalize_payload(item)
            for key, item in sorted(value.items(), key=lambda pair: str(pair[0]))
            if str(key) not in _OMIT_PAYLOAD_KEYS
        }
    if isinstance(value, list):
        return [_normalize_payload(item) for item in value]
    return value


def is_context_overflow_error(exception: BaseException) -> bool:
    """Recognize permanent provider errors caused by an oversized prompt."""
    message = str(exception).lower()
    status = getattr(exception, "status_code", None)
    if status == 413:
        return True
    return any(marker in message for marker in _CONTEXT_OVERFLOW_MARKERS)


class ChronologicalContextOverflowError(RuntimeError):
    """Raised instead of silently truncating or falling back on text state."""


@dataclass(frozen=True)
class ChronologicalEvidenceEntry:
    seq: int
    round: int
    source: str
    event_type: str
    payload: Any
    event_id: str

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


class ChronologicalEvidenceContext:
    """An idempotent, append-only sequence with deterministic text rendering."""

    VERSION = 1

    def __init__(self, entries: Optional[List[ChronologicalEvidenceEntry]] = None) -> None:
        self._entries: List[ChronologicalEvidenceEntry] = list(entries or [])
        self._event_ids = {entry.event_id for entry in self._entries}
        self._max_rendered_chars = len(self.render()) if self._entries else 0
        self.context_overflow = False

    @property
    def entries(self) -> List[ChronologicalEvidenceEntry]:
        return list(self._entries)

    def append(
        self,
        *,
        round_no: int,
        source: str,
        event_type: str,
        payload: Any,
        event_id: Optional[str] = None,
    ) -> Optional[ChronologicalEvidenceEntry]:
        normalized_source = str(source or "unknown").strip() or "unknown"
        normalized_type = str(event_type or "event").strip() or "event"
        normalized_id = str(
            event_id
            or f"r{int(round_no)}:{normalized_source}:{normalized_type}:{len(self._entries) + 1}"
        )
        if normalized_id in self._event_ids:
            return None
        entry = ChronologicalEvidenceEntry(
            seq=len(self._entries) + 1,
            round=int(round_no),
            source=normalized_source,
            event_type=normalized_type,
            payload=_normalize_payload(payload),
            event_id=normalized_id,
        )
        self._entries.append(entry)
        self._event_ids.add(normalized_id)
        rendered_chars = len(self.render())
        self._max_rendered_chars = max(self._max_rendered_chars, rendered_chars)
        return entry

    def render(self) -> str:
        blocks: List[str] = []
        for entry in self._entries:
            header = (
                f"[EVENT {entry.seq:04d} | ROUND {entry.round} | "
                f"SOURCE {entry.source} | TYPE {entry.event_type} | ID {entry.event_id}]"
            )
            payload = json.dumps(
                entry.payload,
                ensure_ascii=False,
                sort_keys=True,
                indent=2,
            )
            blocks.append(f"{header}\n{payload}")
        return "\n\n".join(blocks)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "version": self.VERSION,
            "entries": [entry.to_dict() for entry in self._entries],
            "rendered_text": self.render(),
            "context_overflow": bool(self.context_overflow),
            "max_rendered_chars": int(self._max_rendered_chars),
        }

    @classmethod
    def from_dict(cls, payload: Optional[Dict[str, Any]]) -> "ChronologicalEvidenceContext":
        entries: List[ChronologicalEvidenceEntry] = []
        for raw in (payload or {}).get("entries") or []:
            if not isinstance(raw, dict):
                continue
            entries.append(
                ChronologicalEvidenceEntry(
                    seq=int(raw.get("seq") or len(entries) + 1),
                    round=int(raw.get("round") or 0),
                    source=str(raw.get("source") or "unknown"),
                    event_type=str(raw.get("event_type") or "event"),
                    payload=_normalize_payload(raw.get("payload")),
                    event_id=str(
                        raw.get("event_id")
                        or f"legacy:{len(entries) + 1}"
                    ),
                )
            )
        context = cls(entries)
        context.context_overflow = bool((payload or {}).get("context_overflow", False))
        context._max_rendered_chars = max(
            context._max_rendered_chars,
            int((payload or {}).get("max_rendered_chars", 0) or 0),
        )
        return context

    def stats(self) -> Dict[str, Any]:
        by_type: Dict[str, int] = {}
        by_source: Dict[str, int] = {}
        decisions = 0
        critic_assessments = 0
        retractions = 0
        for entry in self._entries:
            by_type[entry.event_type] = by_type.get(entry.event_type, 0) + 1
            by_source[entry.source] = by_source.get(entry.source, 0) + 1
            if entry.event_type == "supervisor_decision":
                decisions += 1
            if entry.event_type == "critic_assessment":
                critic_assessments += 1
                verdict = str((entry.payload or {}).get("verdict") or "") if isinstance(entry.payload, dict) else ""
                if verdict == "retract_evidence":
                    retractions += 1
        rendered_chars = len(self.render())
        return {
            "entries": len(self._entries),
            "events_by_type": by_type,
            "events_by_source": by_source,
            "supervisor_decisions": decisions,
            "critic_assessments": critic_assessments,
            "critic_retractions": retractions,
            "final_context_chars": rendered_chars,
            "max_context_chars": max(self._max_rendered_chars, rendered_chars),
            "context_overflow": bool(self.context_overflow),
        }


@dataclass
class ChronologicalAgentAction:
    route_action: str
    rationale: str = ""
    target_slice_ids: List[str] = field(default_factory=list)
    target_hyp_ids: List[str] = field(default_factory=list)
    criticize_pairs: List[List[str]] = field(default_factory=list)
    missing_cue_types: List[str] = field(default_factory=list)
    intent: str = ""
    phase: str = ""
    success_criteria: str = ""
    legal_actions: List[str] = field(default_factory=list)
    source: str = "llm"
    stop: bool = False

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


class ChronologicalContextAgent:
    """LLM supervisor that can observe only the chronological text ledger."""

    def __init__(self, *, llm: Any = None, max_requeries: int = 2) -> None:
        self.llm = llm
        self.max_requeries = max_requeries
        self.trajectory: List[Dict[str, Any]] = []

    @staticmethod
    def _fallback(legal_actions: List[str], procedural: Dict[str, Any]) -> ChronologicalAgentAction:
        suggested = str(procedural.get("fallback_action") or "")
        preferred = [
            suggested,
            ACTION_GEO_BOOTSTRAP,
            ACTION_ASK_SLICE,
            ACTION_GEO_SYNTHESIS,
            ACTION_ASK_CRITIC,
            ACTION_FINALIZE,
        ]
        route = next((action for action in preferred if action in legal_actions), ACTION_FINALIZE)
        return ChronologicalAgentAction(
            route_action=route,
            rationale="deterministic chronological fallback",
            legal_actions=list(legal_actions),
            source="fallback",
            stop=route == ACTION_FINALIZE,
            phase=str(procedural.get("suggested_phase") or ""),
        )

    async def step(
        self,
        *,
        context_text: str,
        legal_actions: List[str],
        procedural: Dict[str, Any],
        round_no: int,
        max_rounds: int,
        image_path: Optional[str] = None,
        config: Optional[Dict[str, Any]] = None,
    ) -> ChronologicalAgentAction:
        legal = [action for action in legal_actions if action in CHRONOLOGICAL_ACTIONS]
        fallback = self._fallback(legal, procedural)
        if not legal or round_no > max_rounds or legal == [ACTION_FINALIZE]:
            fallback.stop = True
            self._record(round_no, fallback)
            return fallback

        from langchain_core.messages import HumanMessage, SystemMessage
        from osint_agents.utils.models import langchain_llm

        prompt_payload = {
            "round": round_no,
            "max_rounds": max_rounds,
            "legal_actions": legal,
            "procedural_state": _normalize_payload(procedural),
            "chronological_evidence_context": context_text,
            "schema": {
                "route_action": "one of legal_actions",
                "rationale": "brief evidence-state rationale",
                "target_slice_ids": [],
                "target_hyp_ids": [],
                "criticize_pairs": [["candidate_or_evidence_a", "candidate_or_evidence_b"]],
                "missing_cue_types": [],
                "intent": "worker instruction",
                "phase": "bootstrap|collect_obs|ground_candidates|compare|finalize",
                "success_criteria": "useful progress criterion",
            },
        }
        text_content = json.dumps(prompt_payload, ensure_ascii=False, indent=2)
        human_content: Any = text_content
        if image_path and os.path.isfile(image_path):
            from osint_agents.utils.image_utils import prepare_image_for_locator
            try:
                image_url = prepare_image_for_locator(image_path)
                human_content = [
                    {"type": "image_url", "image_url": {"url": image_url}},
                    {"type": "text", "text": text_content},
                ]
            except Exception:
                human_content = text_content
        messages = [
            SystemMessage(content=_CHRONOLOGICAL_SUPERVISOR_PROMPT),
            HumanMessage(content=human_content),
        ]
        action = fallback
        model = self.llm or langchain_llm
        for attempt in range(self.max_requeries + 1):
            try:
                response = await ainvoke_with_retry(
                    model,
                    messages,
                    config=config or {},
                    label=f"ChronologicalSupervisor-r{round_no}-a{attempt}",
                )
                raw = getattr(response, "content", str(response))
                parsed = safe_json_loads_from_text(
                    raw,
                    attempt_repair=True,
                    label=f"ChronologicalSupervisor-r{round_no}",
                )
                if not isinstance(parsed, dict):
                    raise ValueError("supervisor response is not a JSON object")
                route = str(parsed.get("route_action") or parsed.get("action") or "")
                if route not in legal:
                    raise ValueError(f"route_action={route!r} not in {legal!r}")
                pairs = []
                for pair in parsed.get("criticize_pairs") or []:
                    if isinstance(pair, (list, tuple)) and len(pair) >= 2:
                        pairs.append([str(pair[0]), str(pair[1])])
                action = ChronologicalAgentAction(
                    route_action=route,
                    rationale=str(parsed.get("rationale") or "chronological decision")[:600],
                    target_slice_ids=[str(x) for x in (parsed.get("target_slice_ids") or []) if x],
                    target_hyp_ids=[str(x) for x in (parsed.get("target_hyp_ids") or []) if x],
                    criticize_pairs=pairs,
                    missing_cue_types=[str(x) for x in (parsed.get("missing_cue_types") or []) if x],
                    intent=str(parsed.get("intent") or "")[:600],
                    phase=str(parsed.get("phase") or ""),
                    success_criteria=str(parsed.get("success_criteria") or "")[:600],
                    legal_actions=legal,
                    source="llm",
                    stop=route == ACTION_FINALIZE,
                )
                break
            except Exception as exc:
                if is_context_overflow_error(exc):
                    raise ChronologicalContextOverflowError(
                        "Chronological structured-text context exceeded the "
                        f"provider limit at round {round_no}: {exc}"
                    ) from exc
                if attempt >= self.max_requeries:
                    action = fallback
                    action.rationale += f"; LLM decision failed: {exc}"
        self._record(round_no, action)
        return action

    def _record(self, round_no: int, action: ChronologicalAgentAction) -> None:
        self.trajectory.append({"round": int(round_no), "action": action.to_dict()})


_CHRONOLOGICAL_SUPERVISOR_PROMPT = """You are the supervisor of a geolocation pipeline.
Your only persistent evidential state is the chronological structured-text context
provided by the user. Do not assume a hidden graph, ranking, closure, open-issue
detector, or deleted evidence. Later critic assessments may correct earlier events,
but earlier events remain visible. Choose exactly one route_action from legal_actions.
Use geo_bootstrap for initial candidates, ask_slice for visual evidence, geo_synthesis
to refine grounded evidence, ask_critic for explicit comparisons, and finalize only
when the accumulated text supports a concrete best candidate. Return only JSON
matching the supplied schema. Never emit graph-edit or commit_decision actions."""


CHRONOLOGICAL_CRITIC_PROMPT = """You are the Critic worker in a geolocation pipeline.
Assess candidate/evidence conflicts using only the supplied chronological context.
You cannot delete evidence or edit a graph. Return one JSON object with:
assessment_id, target_candidate_ids, target_evidence_ids, verdict, reasoning.
verdict must be prefer_a, prefer_b, inconclusive, or retract_evidence. Prefer
inconclusive when evidence is generic, non-exclusive, or insufficient."""
