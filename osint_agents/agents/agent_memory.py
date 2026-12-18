"""Runtime memory for the SWE-agent-style CSG subject agent."""

from __future__ import annotations

from collections import Counter
from dataclasses import dataclass, field, asdict
from typing import Any, Dict, List, Optional


def _action_key(action: Any) -> str:
    data = action.to_dict() if hasattr(action, "to_dict") else dict(action or {})
    return "|".join(
        str(x)
        for x in (
            data.get("route_action", ""),
            data.get("issue_key", ""),
            data.get("strategy", ""),
            ",".join(data.get("target_slice_ids") or []),
            ",".join(data.get("target_hyp_ids") or []),
        )
    )


@dataclass
class MemoryTurn:
    round: int
    observation_summary: Dict[str, Any]
    action: Dict[str, Any]
    pending_action: Optional[Dict[str, Any]]
    worker: str = ""
    applied_ops: int = 0
    effective_progress: bool = False
    graph_delta: Dict[str, Any] = field(default_factory=dict)
    validation_ok: bool = True
    validation_errors: List[str] = field(default_factory=list)
    csg_stats: Dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


@dataclass
class AgentRuntimeMemory:
    max_recent_turns: int = 5
    turns: List[MemoryTurn] = field(default_factory=list)
    action_counts: Counter = field(default_factory=Counter)
    issue_attempts: Counter = field(default_factory=Counter)
    issue_no_progress: Counter = field(default_factory=Counter)
    issue_route_no_progress: Counter = field(default_factory=Counter)
    consecutive_noop: int = 0
    last_top_hypothesis_id: Optional[str] = None
    champion_switches: int = 0

    def before_action(self, *, snapshot: Any, action: Any) -> None:
        self.action_counts[_action_key(action)] += 1
        data = action.to_dict() if hasattr(action, "to_dict") else {}
        issue_key = data.get("issue_key")
        if issue_key:
            self.issue_attempts[str(issue_key)] += 1
        top = snapshot.top() if hasattr(snapshot, "top") else None
        if self.last_top_hypothesis_id is not None and top != self.last_top_hypothesis_id:
            self.champion_switches += 1
        self.last_top_hypothesis_id = top

    def after_step(
        self,
        *,
        snapshot: Any,
        action: Any,
        pending_action: Any,
        worker: str,
        env_observation: Any,
        csg_stats: Dict[str, Any],
    ) -> None:
        action_dict = action.to_dict() if hasattr(action, "to_dict") else {}
        validation = getattr(env_observation, "validation", None)
        delta_obj = getattr(env_observation, "graph_delta", None)
        delta = delta_obj.to_dict() if hasattr(delta_obj, "to_dict") else dict(delta_obj or {})
        applied_ops = int(getattr(env_observation, "applied_ops", 0) or 0)
        effective = bool(delta.get("effective_progress")) or applied_ops > 0 and not delta
        issue_key = action_dict.get("issue_key")
        route_action = str(action_dict.get("route_action") or "").strip()
        route_key = f"{issue_key}|{route_action}" if issue_key and route_action else ""
        if effective:
            self.consecutive_noop = 0
            if issue_key:
                self.issue_no_progress[str(issue_key)] = 0
            if route_key:
                self.issue_route_no_progress[route_key] = 0
        else:
            self.consecutive_noop += 1
            if issue_key:
                self.issue_no_progress[str(issue_key)] += 1
            if route_key:
                self.issue_route_no_progress[route_key] += 1
        self.turns.append(
            MemoryTurn(
                round=int(getattr(snapshot, "round", 0) or 0),
                observation_summary=self.snapshot_summary(snapshot),
                action=action_dict,
                pending_action=pending_action.to_dict() if hasattr(pending_action, "to_dict") else None,
                worker=worker,
                applied_ops=applied_ops,
                effective_progress=effective,
                graph_delta=delta,
                validation_ok=bool(getattr(validation, "ok", True)),
                validation_errors=list(getattr(validation, "errors", []) or [])[:5],
                csg_stats=dict(csg_stats or {}),
            )
        )

    def brief(self) -> Dict[str, Any]:
        repeated = [
            {"action_key": key, "count": count}
            for key, count in self.action_counts.most_common(6)
            if count > 1
        ]
        no_progress = [
            {"issue_key": key, "count": count}
            for key, count in self.issue_no_progress.most_common(8)
            if count > 0
        ]
        no_progress_routes = [
            {
                "issue_key": parts[0],
                "route_action": parts[1],
                "count": count,
            }
            for key, count in self.issue_route_no_progress.most_common(12)
            if count > 0
            for parts in [str(key).split("|", 1)]
            if len(parts) == 2
        ]

        # Hypothesis-generation stall: geo_synthesis attempted ≥2 times on the
        # same issue without producing effective graph progress.  Surface this
        # as an explicit field so the LLM receives a clear narrative signal to
        # stop trying to force new hypotheses for those issues.
        GEO_SYNTHESIS_STALL_THRESHOLD = 2
        stalled_hyp_gen_issues = [
            {
                "issue_key": parts[0],
                "geo_synthesis_attempts_without_progress": count,
            }
            for key, count in self.issue_route_no_progress.most_common()
            if count >= GEO_SYNTHESIS_STALL_THRESHOLD
            for parts in [str(key).split("|", 1)]
            if len(parts) == 2 and parts[1] in ("geo_synthesis", "ask_geo_synthesis")
        ]
        if stalled_hyp_gen_issues:
            stalled_issue_keys = [item["issue_key"] for item in stalled_hyp_gen_issues]
            hyp_gen_stall = {
                "stalled": True,
                "stalled_issue_keys": stalled_issue_keys,
                "warning": (
                    f"Hypothesis generation (geo_synthesis) has been attempted "
                    f"{stalled_hyp_gen_issues[0]['geo_synthesis_attempts_without_progress']} or more "
                    f"times without effective graph progress for issue(s) "
                    f"{stalled_issue_keys}. "
                    "Do NOT attempt further geo_synthesis for these issues. "
                    "The hypothesis space is saturated under current observations. "
                    "Either collect new discriminative evidence via ask_slice, "
                    "or accept the current state via commit_decision."
                ),
            }
        else:
            hyp_gen_stall = {"stalled": False}

        return {
            "recent_turns": [t.to_dict() for t in self.turns[-self.max_recent_turns :]],
            "repeated_actions": repeated,
            "issue_attempts": [
                {"issue_key": key, "count": count}
                for key, count in self.issue_attempts.most_common(8)
            ],
            "no_progress_issues": no_progress,
            "no_progress_routes": no_progress_routes,
            "blocked_actions": self.blocked_actions(),
            "consecutive_noop": self.consecutive_noop,
            "last_top_hypothesis_id": self.last_top_hypothesis_id,
            "champion_switches": self.champion_switches,
            "hypothesis_generation_stall": hyp_gen_stall,
        }

    def blocked_actions(self) -> List[Dict[str, Any]]:
        out: List[Dict[str, Any]] = []
        blocked_routes = {
            str(k)
            for k, v in self.issue_route_no_progress.items()
            if int(v or 0) >= 2
        }
        for turn in self.turns:
            issue_key = turn.action.get("issue_key")
            route_action = str(turn.action.get("route_action") or "").strip()
            route_key = f"{issue_key}|{route_action}" if issue_key and route_action else ""
            if route_key not in blocked_routes:
                continue
            out.append(
                {
                    "issue_key": issue_key,
                    "route_action": turn.action.get("route_action"),
                    "strategy": turn.action.get("strategy"),
                    "target_slice_ids": turn.action.get("target_slice_ids") or [],
                    "target_hyp_ids": turn.action.get("target_hyp_ids") or [],
                    "reason": "repeated no effective graph progress",
                }
            )
        return out[-8:]

    def to_dict(self) -> Dict[str, Any]:
        return {
            "turns": [t.to_dict() for t in self.turns],
            "action_counts": dict(self.action_counts),
            "issue_attempts": dict(self.issue_attempts),
            "issue_no_progress": dict(self.issue_no_progress),
            "issue_route_no_progress": dict(self.issue_route_no_progress),
            "consecutive_noop": self.consecutive_noop,
            "last_top_hypothesis_id": self.last_top_hypothesis_id,
            "champion_switches": self.champion_switches,
        }

    @staticmethod
    def snapshot_summary(snapshot: Any) -> Dict[str, Any]:
        issues = getattr(snapshot, "open_issues", None) or getattr(snapshot, "open_conflicts", []) or []
        trimmed_issues = []
        for issue in issues[:5]:
            issue_dict = issue.to_dict() if hasattr(issue, "to_dict") else dict(issue or {})
            trimmed_issue = {
                "key": issue_dict.get("key"),
                "issue_type": issue_dict.get("issue_type"),
                "hyp_id": issue_dict.get("hyp_id"),
                "cue_type": issue_dict.get("cue_type")
            }
            trimmed_issues.append(trimmed_issue)
        return {
            "ranking_top": list(getattr(snapshot, "ranking", []) or [])[:5],
            "open_issues": trimmed_issues,
            "should_stop": bool(getattr(snapshot, "should_stop", False)),
            "stop_reason": getattr(snapshot, "stop_reason", ""),
            "phi_delta": getattr(snapshot, "phi_delta", None),
        }
