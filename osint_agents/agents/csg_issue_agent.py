"""Subject-agent decision layer for unresolved CSG issues.

This module owns the observe-side policy boundary from Sec. 3.3 / Algorithm 1:
it selects one issue, exposes only legal route actions, parses/validates the
agent response, and converts the selected route into a worker request or a
GraphEditOp-producing commit decision. Worker execution remains in the
SupervisorRunner/coordinator.
"""

from __future__ import annotations

import json
import os
from dataclasses import asdict, dataclass, field
from typing import Any, Dict, List, Optional, Tuple

from osint_agents.agents.action_sampler import CSGActionSampler
from osint_agents.agents.dispatch_modes import (
    SUPERVISOR_POLICY_LLM,
    SUPERVISOR_POLICY_UNIFORM_RANDOM_LEGAL,
    choose_uniform_legal_action,
    normalize_supervisor_policy,
)
from osint_agents.exceptions import OSINTAgentError
from osint_agents.graph.messages import (
    ACTION_ASK_CRITIC,
    ACTION_ASK_SLICE,
    ACTION_COMMIT_DECISION,
    ACTION_FINALIZE,
    ACTION_GEO_BOOTSTRAP,
    ACTION_GEO_SYNTHESIS,
)
from osint_agents.graph.planner import PendingAction, is_planner_exhausted
from osint_agents.utils.json_utils import parse_agent_response
from osint_agents.utils.logger import get_logger

logger = get_logger(__name__)

ISSUE_PRIORITY = {"FACTUAL": 10, "CYCLE": 20, "PEER_TIE": 30, "RESOLUTION": 40}

# Minimum exploration required before a "give-up" commit (accept_ambiguity /
# accept_depth_shortfall) may be offered.  Such commits resolve an issue by
# accepting the current ambiguity/shortfall instead of fighting on, so they must
# not fire at the start of a run -- the agent must first have had a chance to
# refine toward the target depth.  See ``_ambiguity_commit_allowed``.
MIN_ROUNDS_BEFORE_AMBIGUITY_COMMIT = int(
    os.environ.get("OSINT_MIN_ROUNDS_BEFORE_AMBIGUITY", "4")
)


@dataclass
class CSGAgentAction:
    """Structured decision selected by the subject agent.

    The action is deliberately richer than ``PendingAction`` because it also
    carries audit metadata, primitive traces, and replay fields. Only
    ``to_pending_action`` crosses into the planner/worker boundary.
    """

    route_action: str
    rationale: str = ""
    capability: str = ""
    strategy: str = ""
    expected_effect: str = ""
    decision_op: str = ""
    mode: str = ""
    work_mode: str = ""
    issue_key: Optional[str] = None
    issue_type: Optional[str] = None
    related_issue_keys: List[str] = field(default_factory=list)
    peer_key: Optional[str] = None
    alternatives: List[str] = field(default_factory=list)
    target_slice_ids: List[str] = field(default_factory=list)
    target_hyp_ids: List[str] = field(default_factory=list)
    parent_hyp_id: Optional[str] = None
    criticize_pairs: List[Tuple[str, str]] = field(default_factory=list)
    missing_cue_types: List[str] = field(default_factory=list)
    actual_depth: Optional[int] = None
    target_depth: Optional[int] = None
    action_value: Optional[float] = None
    target_edge: Dict[str, Any] = field(default_factory=dict)
    target_node_id: str = ""
    audit_reason: str = ""
    audit_verdict: str = ""
    needs_critic_review: bool = False
    selected_issue: Dict[str, Any] = field(default_factory=dict)
    inspection: Dict[str, Any] = field(default_factory=dict)
    worker_request: Dict[str, Any] = field(default_factory=dict)
    primitive_trace: List[Dict[str, Any]] = field(default_factory=list)
    agenda_phase: str = ""
    success_criteria: str = ""
    legal_actions: List[str] = field(default_factory=list)
    preferred_actions: List[str] = field(default_factory=list)
    chosen_action: str = ""
    chosen_by: str = ""
    stop: bool = False
    source: str = "agent"
    batch_decisions: List[Dict[str, Any]] = field(default_factory=list)

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)

    def to_pending_action(self, *, plan_hint: Optional[PendingAction] = None) -> Optional[PendingAction]:
        """Translate a validated route into the planner's worker contract."""
        if self.route_action == ACTION_COMMIT_DECISION:
            return None
        if self.route_action == ACTION_FINALIZE or self.stop:
            return PendingAction(capability="finalize", triggered_by=self.issue_key or "agent:finalize")
        hint = plan_hint
        triggered_by = self.issue_key or (hint.triggered_by if hint else "")
        intent = self.strategy or self.rationale or (hint.intent if hint else "")
        if self.route_action == ACTION_ASK_CRITIC:
            return PendingAction(
                capability="criticize",
                criticize_pairs=self.criticize_pairs or (list(hint.criticize_pairs) if hint else []),
                cycle_id=hint.cycle_id if hint else None,
                target_hyp_ids=self.target_hyp_ids or (list(hint.target_hyp_ids) if hint else []),
                related_issue_keys=self.related_issue_keys or (list(hint.related_issue_keys) if hint else []),
                peer_key=self.peer_key or (hint.peer_key if hint else None),
                intent=intent or "criticize",
                phase=self.agenda_phase or (hint.phase if hint else ""),
                success_criteria=self.success_criteria or (hint.success_criteria if hint else ""),
                triggered_by=triggered_by,
            )
        if self.route_action == ACTION_ASK_SLICE:
            return PendingAction(
                capability="execute",
                slice_ids=self.target_slice_ids or (list(hint.slice_ids) if hint else []),
                target_hyp_ids=self.target_hyp_ids or (list(hint.target_hyp_ids) if hint else []),
                related_issue_keys=self.related_issue_keys or (list(hint.related_issue_keys) if hint else []),
                peer_key=self.peer_key or (hint.peer_key if hint else None),
                intent=intent or "explore",
                phase=self.agenda_phase or (hint.phase if hint else ""),
                success_criteria=self.success_criteria or (hint.success_criteria if hint else ""),
                triggered_by=triggered_by,
                missing_cue_types=self.missing_cue_types or (list(hint.missing_cue_types) if hint else []),
                action_value=self.action_value,
            )
        if self.route_action in (ACTION_GEO_BOOTSTRAP, ACTION_GEO_SYNTHESIS):
            mode = self.mode or ("refine" if self.route_action == ACTION_GEO_SYNTHESIS else "initial")
            return PendingAction(
                capability="generate",
                target_hyp_ids=self.target_hyp_ids or (list(hint.target_hyp_ids) if hint else []),
                related_issue_keys=self.related_issue_keys or (list(hint.related_issue_keys) if hint else []),
                mode=mode,
                parent_hyp_id=self.parent_hyp_id or (hint.parent_hyp_id if hint else None),
                peer_key=self.peer_key or (hint.peer_key if hint else None),
                intent=intent or "generate hypotheses",
                phase=self.agenda_phase or (hint.phase if hint else ""),
                success_criteria=self.success_criteria or (hint.success_criteria if hint else ""),
                triggered_by=triggered_by,
            )
        return None


class CSGIssueAgent:
    """Choose one legal next action for the CSG supervisor loop.

    The five primitives are represented explicitly:
    ``select_issue`` chooses the work item, ``inspect`` builds compact context,
    ``request`` and ``compare`` describe worker/comparison work, and ``commit``
    records a decision that the runner later converts to graph edits. This
    class does not mutate the graph or execute workers.
    """

    def __init__(
        self,
        *,
        llm: Any = None,
        max_requeries: int = 3,
        action_selection_mode: str = SUPERVISOR_POLICY_LLM,
        random_seed: int = 0,
        random_run_key: str = "",
    ) -> None:
        self.llm = llm
        self.max_requeries = max_requeries
        self.action_selection_mode = normalize_supervisor_policy(
            action_selection_mode
        )
        self.random_seed = int(random_seed)
        self.random_run_key = str(random_run_key or "")
        self.trajectory: List[Dict[str, Any]] = []
        self.action_sampler = CSGActionSampler(CSGAgentAction)

    @staticmethod
    def _issue_kind(issue: Optional[Dict[str, Any]]) -> str:
        if not issue:
            return ""
        return str(issue.get("issue_type") or issue.get("kind") or "").upper()

    def _issue_bundle(
        self,
        primary_issue: Optional[Dict[str, Any]],
        issues: List[Dict[str, Any]],
    ) -> List[Dict[str, Any]]:
        if not primary_issue:
            return []
        primary_key = str(primary_issue.get("key") or "")
        primary_kind = self._issue_kind(primary_issue)
        peer_key = str(primary_issue.get("peer_key") or "")
        hyp_id = str(primary_issue.get("hyp_id") or "")
        source_slice_id = str(primary_issue.get("source_slice_id") or primary_issue.get("segment_id") or "")
        refute_id = str(primary_issue.get("refute_obs_id") or primary_issue.get("refute_id") or "")
        related: List[Dict[str, Any]] = []
        for issue in issues:
            if not isinstance(issue, dict):
                continue
            issue_key = str(issue.get("key") or "")
            if not issue_key or issue_key == primary_key:
                continue
            kind = self._issue_kind(issue)
            same_bundle = False
            if primary_kind == "PEER_TIE" and peer_key and str(issue.get("peer_key") or "") == peer_key:
                same_bundle = True
            elif primary_kind == "FACTUAL":
                if hyp_id and str(issue.get("hyp_id") or "") == hyp_id:
                    same_bundle = True
                if refute_id and str(issue.get("refute_obs_id") or issue.get("refute_id") or "") == refute_id:
                    same_bundle = True
                if source_slice_id and str(issue.get("source_slice_id") or issue.get("segment_id") or "") == source_slice_id:
                    same_bundle = True
            elif primary_kind == "RESOLUTION" and hyp_id and str(issue.get("hyp_id") or "") == hyp_id:
                same_bundle = True
            elif primary_kind == "CYCLE" and kind == "CYCLE":
                cycle_a = str(primary_issue.get("cycle_id") or primary_key)
                cycle_b = str(issue.get("cycle_id") or issue_key)
                same_bundle = cycle_a == cycle_b
            if same_bundle:
                related.append(issue)
        return related[:3]

    def _route_attempts(
        self,
        memory: Optional[Dict[str, Any]],
        issue_key: Any,
    ) -> Dict[str, int]:
        out: Dict[str, int] = {}
        if not memory or not issue_key:
            return out
        for item in memory.get("recent_turns") or []:
            action = item.get("action") or {}
            if action.get("issue_key") != issue_key:
                continue
            route = str(action.get("route_action") or "")
            if route:
                out[route] = out.get(route, 0) + 1
        return out

    def _agenda_for_issue(
        self,
        issue: Optional[Dict[str, Any]],
        *,
        related_issues: Optional[List[Dict[str, Any]]] = None,
        memory: Optional[Dict[str, Any]] = None,
    ) -> Dict[str, Any]:
        if not issue:
            return {
                "issue_key": "",
                "issue_kind": "",
                "phase": "bootstrap",
                "status": "active",
                "related_issue_keys": [],
                "route_attempts": {},
                "blocked_routes": [],
                "next_route_hints": [],
                "success_criteria": "bootstrap the graph with initial hypotheses",
            }
        issue_key = str(issue.get("key") or "")
        kind = self._issue_kind(issue)
        route_attempts = self._route_attempts(memory, issue_key)
        blocked_routes = [
            str(item.get("route_action") or "")
            for item in (memory or {}).get("blocked_actions") or []
            if item.get("issue_key") == issue_key
        ]
        no_progress = self._no_progress(memory, issue_key)
        status = "stalled" if no_progress >= 3 else "active"
        if kind == "FACTUAL":
            has_pairs = bool(issue.get("compare_support_ids") or issue.get("support_obs_ids"))
            if route_attempts.get(ACTION_ASK_SLICE, 0) == 0:
                phase = "collect_obs"
            elif route_attempts.get(ACTION_GEO_SYNTHESIS, 0) == 0 and not has_pairs:
                phase = "ground_candidates"
            else:
                phase = "compare"
            hints = [ACTION_ASK_CRITIC, ACTION_GEO_SYNTHESIS, ACTION_ASK_SLICE]
            success = "produce a resolved support-vs-refute relation or an explicit incomparable ruling"
        elif kind == "PEER_TIE":
            if route_attempts.get(ACTION_ASK_SLICE, 0) == 0:
                phase = "collect_obs"
            elif route_attempts.get(ACTION_GEO_SYNTHESIS, 0) == 0:
                phase = "ground_candidates"
            else:
                phase = "compare"
            if phase == "collect_obs":
                hints = [ACTION_ASK_SLICE, ACTION_GEO_SYNTHESIS, ACTION_ASK_CRITIC]
            elif phase == "ground_candidates":
                hints = [ACTION_GEO_SYNTHESIS, ACTION_ASK_CRITIC, ACTION_ASK_SLICE]
            else:
                hints = [ACTION_ASK_CRITIC, ACTION_ASK_SLICE, ACTION_GEO_SYNTHESIS]
            success = "separate tied candidates or conclude explicit ambiguity"
        elif kind == "RESOLUTION":
            phase = "ground_candidates" if route_attempts.get(ACTION_GEO_SYNTHESIS, 0) == 0 else "collect_obs"
            hints = [ACTION_GEO_SYNTHESIS, ACTION_ASK_SLICE]
            success = "refine the current champion to the next geographic depth"
        elif kind == "CYCLE":
            phase = "compare"
            hints = [ACTION_ASK_CRITIC]
            success = "break or mark the offending dominance cycle"
        else:
            phase = "bootstrap"
            hints = [ACTION_GEO_BOOTSTRAP]
            success = "advance the graph toward an actionable issue"
        return {
            "issue_key": issue_key,
            "issue_kind": kind,
            "phase": phase,
            "status": status,
            "related_issue_keys": [str(x.get("key") or "") for x in (related_issues or []) if x.get("key")],
            "route_attempts": route_attempts,
            "blocked_routes": [route for route in blocked_routes if route],
            "next_route_hints": hints,
            "success_criteria": success,
        }

    # ------------------------------------------------------------------ #
    # Agent primitives from Sec. 3.3.
    # ------------------------------------------------------------------ #
    def select_issue(
        self,
        open_issues: List[Dict[str, Any]],
        snapshot: Any,
        *,
        memory: Optional[Dict[str, Any]] = None,
    ) -> Optional[Dict[str, Any]]:
        """Pick the highest-priority unresolved issue.

        Stalled issues are deprioritized while another issue is available;
        deterministic tie-breakers keep replay and ablation runs stable.
        """
        if not open_issues:
            return None
        ordered = sorted(
            open_issues,
            key=lambda issue: (
                ISSUE_PRIORITY.get(
                    str(issue.get("issue_type") or issue.get("kind") or "").upper(),
                    99,
                ),
                1 if self._agenda_for_issue(issue, memory=memory).get("status") == "stalled" else 0,
                -len(self._issue_bundle(issue, open_issues)),
                str(issue.get("key") or ""),
            ),
        )
        return ordered[0]

    def inspect(self, issue: Optional[Dict[str, Any]], snapshot: Any) -> Dict[str, Any]:
        """Return the compact issue and ranking context shown to the agent."""
        if not issue:
            return {"kind": "bootstrap", "issue": None}
        kind = str(issue.get("issue_type") or issue.get("kind") or "").upper()
        return {
            "key": issue.get("key"),
            "issue_type": kind,
            "kind": issue.get("kind"),
            "hyp_id": issue.get("hyp_id"),
            "hyp_ids": list(issue.get("hyp_ids") or []),
            "peer_key": issue.get("peer_key"),
            "refute_obs_id": issue.get("refute_obs_id") or issue.get("refute_id"),
            "support_obs_ids": list(issue.get("support_obs_ids") or []),
            "compare_support_ids": list(issue.get("compare_support_ids") or []),
            "source_slice_id": issue.get("source_slice_id") or issue.get("segment_id"),
            "missing_cue_types": list(issue.get("missing_cue_types") or []),
            "actual_depth": issue.get("actual_depth"),
            "target_depth": issue.get("target_depth"),
            "ranking_top": list(getattr(snapshot, "ranking", []) or [])[:5],
        }

    def _issue_context(
        self,
        snapshot: Any,
        *,
        memory: Optional[Dict[str, Any]] = None,
        issue_override: Optional[Dict[str, Any]] = None,
        pending: Optional[PendingAction] = None,
    ) -> Tuple[Optional[Dict[str, Any]], List[Dict[str, Any]], Dict[str, Any]]:
        issues = getattr(snapshot, "open_issues", None) or getattr(snapshot, "open_conflicts", []) or []
        primary = issue_override
        if primary is None and pending and getattr(pending, "triggered_by", None):
            primary = self._issue_by_key(issues, pending.triggered_by)
        if primary is None:
            primary = self.select_issue(issues, snapshot, memory=memory)
        related = self._issue_bundle(primary, issues) if primary else []
        agenda = self._agenda_for_issue(primary, related_issues=related, memory=memory)
        return primary, related, agenda

    def request(self, worker: str, query: Dict[str, Any]) -> Dict[str, Any]:
        """Describe a worker call without executing it."""
        return {"worker": worker, "query": query}

    def compare(self, x: str, y: str, context: Optional[str] = None) -> Dict[str, Any]:
        """Describe an evidence or hypothesis comparison request."""
        return {
            "x": x,
            "y": y,
            "context": context,
            "comparison_type": "hypothesis" if context else "observation",
        }

    def commit(self, decision: Dict[str, Any]) -> Dict[str, Any]:
        """Describe a decision that the runner will convert to graph edits."""
        return {"decision": decision}

    def _decision_menu(
        self,
        *,
        snapshot: Any,
        pending: Optional[PendingAction],
        graph_round: int,
        max_rounds: int,
        has_segments: bool,
        memory: Optional[Dict[str, Any]] = None,
        audit_candidates: Optional[Dict[str, Any]] = None,
    ) -> Dict[str, Any]:
        issue, related_issues, agenda = self._issue_context(snapshot, memory=memory, pending=pending)
        issue = issue or {}
        kind = str(issue.get("issue_type") or issue.get("kind") or "").upper()
        # Only let semantic-audit candidates influence legal/preferred actions
        # when they are already strong enough to auto-commit by policy.
        # Otherwise weak audit hints can pollute the action menu and tempt the
        # LLM into premature `commit_decision` shortcuts such as accepting
        # ambiguity before exploration.
        top_audit = self._audit_policy_action(audit_candidates)

        if not has_segments or graph_round > max_rounds or getattr(snapshot, "should_stop", False):
            return {
                "issue_kind": kind,
                "primary_issue_key": issue.get("key"),
                "related_issue_keys": agenda.get("related_issue_keys", []),
                "agenda": agenda,
                "legal_actions": [ACTION_FINALIZE],
                "preferred_actions": [ACTION_FINALIZE],
            }

        # Planner deadlock: all issue-driven and exploration paths are exhausted
        # while open issues remain. Stop and preserve those issues instead of
        # inventing a route outside the planner contract.
        if is_planner_exhausted(pending):
            open_issue_kinds = sorted(
                {str(c.get("kind") or c.get("issue_type") or "?") for c in (getattr(snapshot, "open_issues", None) or [])}
            )
            return {
                "issue_kind": kind,
                "primary_issue_key": issue.get("key"),
                "related_issue_keys": agenda.get("related_issue_keys", []),
                "agenda": agenda,
                "legal_actions": [ACTION_FINALIZE],
                "preferred_actions": [ACTION_FINALIZE],
                "planner_exhausted": True,
                "planner_exhausted_reason": (
                    "All slice analysis slots are full and every issue-driven path "
                    "(factual critic, peer-tie exploration, resolution refinement) "
                    "has been exhausted or blocked by the issue registry. "
                    f"Remaining open issue kinds: {open_issue_kinds}. "
                    "Stop now and preserve the unresolved issues in the output "
                    "rather than forcing further analysis."
                ),
            }

        if pending is None:
            if top_audit:
                return {
                    "issue_kind": kind,
                    "primary_issue_key": issue.get("key"),
                    "related_issue_keys": agenda.get("related_issue_keys", []),
                    "agenda": agenda,
                    "legal_actions": [ACTION_COMMIT_DECISION, ACTION_FINALIZE],
                    "preferred_actions": [ACTION_COMMIT_DECISION, ACTION_FINALIZE],
                }
            return {
                "issue_kind": kind,
                "primary_issue_key": issue.get("key"),
                "related_issue_keys": agenda.get("related_issue_keys", []),
                "agenda": agenda,
                "legal_actions": [ACTION_FINALIZE],
                "preferred_actions": [ACTION_FINALIZE],
            }

        seed_route = self._from_pending(pending).route_action
        blocked_routes = set(agenda.get("blocked_routes") or [])

        if kind == "PEER_TIE":
            legal = []
            if self._can_request_slice(issue, pending, has_segments=has_segments) and ACTION_ASK_SLICE not in blocked_routes:
                legal.append(ACTION_ASK_SLICE)
            if self._can_run_geo_synthesis(issue, pending) and ACTION_GEO_SYNTHESIS not in blocked_routes:
                legal.append(ACTION_GEO_SYNTHESIS)
            if self._can_run_critic(issue, pending, kind) and ACTION_ASK_CRITIC not in blocked_routes:
                legal.append(ACTION_ASK_CRITIC)
            phase = str(agenda.get("phase") or "")
            preferred_seed = seed_route
            if phase == "compare" and ACTION_ASK_CRITIC in legal:
                preferred_seed = ACTION_ASK_CRITIC
            elif phase == "collect_obs" and ACTION_ASK_SLICE in legal:
                preferred_seed = ACTION_ASK_SLICE
            elif phase == "ground_candidates" and ACTION_GEO_SYNTHESIS in legal:
                preferred_seed = ACTION_GEO_SYNTHESIS
            preferred = self._preferred_routes(
                legal=legal,
                seed_route=preferred_seed,
                fallback_order=list(agenda.get("next_route_hints") or [ACTION_GEO_SYNTHESIS, ACTION_ASK_SLICE, ACTION_ASK_CRITIC]),
                issue_key=issue.get("key"),
                memory=memory,
            )
            if self._ambiguity_commit_allowed(memory, issue.get("key"), graph_round=graph_round, kind="PEER_TIE"):
                legal.append(ACTION_COMMIT_DECISION)
            if top_audit:
                legal.append(ACTION_COMMIT_DECISION)
            if not legal:
                legal = [ACTION_FINALIZE]
                preferred = [ACTION_FINALIZE]
            elif top_audit and ACTION_COMMIT_DECISION not in preferred:
                preferred = [ACTION_COMMIT_DECISION] + preferred
            return {
                "issue_kind": kind,
                "primary_issue_key": issue.get("key"),
                "related_issue_keys": agenda.get("related_issue_keys", []),
                "agenda": agenda,
                "legal_actions": legal,
                "preferred_actions": preferred,
            }

        if kind == "FACTUAL":
            legal = []
            if self._can_run_critic(issue, pending, kind) and ACTION_ASK_CRITIC not in blocked_routes:
                legal.append(ACTION_ASK_CRITIC)
            if self._can_run_geo_synthesis(issue, pending) and ACTION_GEO_SYNTHESIS not in blocked_routes:
                legal.append(ACTION_GEO_SYNTHESIS)
            if self._can_request_slice(issue, pending, has_segments=has_segments) and ACTION_ASK_SLICE not in blocked_routes:
                legal.append(ACTION_ASK_SLICE)
            preferred = self._preferred_routes(
                legal=legal,
                seed_route=seed_route,
                fallback_order=list(agenda.get("next_route_hints") or [ACTION_ASK_CRITIC, ACTION_GEO_SYNTHESIS, ACTION_ASK_SLICE]),
                issue_key=issue.get("key"),
                memory=memory,
            )
            if self._should_degrade_issue(memory, issue.get("key")):
                legal.append(ACTION_COMMIT_DECISION)
            if top_audit:
                legal.append(ACTION_COMMIT_DECISION)
            if not legal:
                legal = [ACTION_FINALIZE]
                preferred = [ACTION_FINALIZE]
            elif top_audit and ACTION_COMMIT_DECISION not in preferred:
                preferred = [ACTION_COMMIT_DECISION] + preferred
            return {
                "issue_kind": kind,
                "primary_issue_key": issue.get("key"),
                "related_issue_keys": agenda.get("related_issue_keys", []),
                "agenda": agenda,
                "legal_actions": legal,
                "preferred_actions": preferred,
            }

        if kind == "CYCLE":
            legal = [ACTION_ASK_CRITIC]
            if self._should_degrade_issue(memory, issue.get("key")):
                legal.append(ACTION_COMMIT_DECISION)
            return {
                "issue_kind": kind,
                "primary_issue_key": issue.get("key"),
                "related_issue_keys": agenda.get("related_issue_keys", []),
                "agenda": agenda,
                "legal_actions": legal,
                "preferred_actions": [ACTION_ASK_CRITIC],
            }

        if kind == "RESOLUTION":
            legal = []
            if self._can_run_geo_synthesis(issue, pending) and ACTION_GEO_SYNTHESIS not in blocked_routes:
                legal.append(ACTION_GEO_SYNTHESIS)
            if self._can_request_slice(issue, pending, has_segments=has_segments) and ACTION_ASK_SLICE not in blocked_routes:
                legal.append(ACTION_ASK_SLICE)
            preferred = self._preferred_routes(
                legal=legal,
                seed_route=seed_route,
                fallback_order=list(agenda.get("next_route_hints") or [ACTION_GEO_SYNTHESIS, ACTION_ASK_SLICE]),
                issue_key=issue.get("key"),
                memory=memory,
            )
            if self._ambiguity_commit_allowed(memory, issue.get("key"), graph_round=graph_round, kind="RESOLUTION"):
                legal.append(ACTION_COMMIT_DECISION)
            if top_audit:
                legal.append(ACTION_COMMIT_DECISION)
            if not legal:
                legal = [ACTION_FINALIZE]
                preferred = [ACTION_FINALIZE]
            elif top_audit and ACTION_COMMIT_DECISION not in preferred:
                preferred = [ACTION_COMMIT_DECISION] + preferred
            return {
                "issue_kind": kind,
                "primary_issue_key": issue.get("key"),
                "related_issue_keys": agenda.get("related_issue_keys", []),
                "agenda": agenda,
                "legal_actions": legal,
                "preferred_actions": preferred,
            }

        route = self._from_pending(pending).route_action
        if top_audit:
            return {
                "issue_kind": kind,
                "primary_issue_key": issue.get("key"),
                "related_issue_keys": agenda.get("related_issue_keys", []),
                "agenda": agenda,
                "legal_actions": [ACTION_COMMIT_DECISION, route],
                "preferred_actions": [ACTION_COMMIT_DECISION, route],
            }
        # No open issue (kind == "") and no pending audit: the graph is issue-free
        # but not yet converged -- otherwise ``should_stop`` above would already
        # have routed to finalize.  The planner still offers an exploration hint
        # (``route``), but the agent must not be pinned to that single route.
        # Offer geo_synthesis (refine toward the target depth) and finalize
        # (stop) alongside it, so the agent can make progress or conclude
        # instead of looping ask_slice until the round budget is gone.  Prefer
        # geo_synthesis first: with no open issue the productive move is to
        # refine depth, not to keep blindly re-exploring slices that have
        # already failed to yield discriminative cues.
        if not kind and route and route != ACTION_FINALIZE:
            legal = self._dedupe_routes(
                [route, ACTION_GEO_SYNTHESIS, ACTION_FINALIZE]
            )
            preferred = self._dedupe_routes(
                [ACTION_GEO_SYNTHESIS, route, ACTION_FINALIZE]
            )
            return {
                "issue_kind": kind,
                "primary_issue_key": issue.get("key"),
                "related_issue_keys": agenda.get("related_issue_keys", []),
                "agenda": agenda,
                "legal_actions": legal,
                "preferred_actions": preferred,
            }
        return {
            "issue_kind": kind,
            "primary_issue_key": issue.get("key"),
            "related_issue_keys": agenda.get("related_issue_keys", []),
            "agenda": agenda,
            "legal_actions": [route],
            "preferred_actions": [route],
        }

    @staticmethod
    def _dedupe_routes(routes: List[str]) -> List[str]:
        seen = set()
        out: List[str] = []
        for route in routes:
            if not route or route in seen:
                continue
            seen.add(route)
            out.append(route)
        return out

    def _preferred_routes(
        self,
        *,
        legal: List[str],
        seed_route: str,
        fallback_order: List[str],
        issue_key: Any,
        memory: Optional[Dict[str, Any]],
    ) -> List[str]:
        preferred = self._dedupe_routes(
            [seed_route] + fallback_order + list(legal)
        )
        preferred = [route for route in preferred if route in set(legal)]
        if len(preferred) <= 1:
            return preferred
        last_route = self._last_route_for_issue(memory, issue_key)
        if last_route and self._route_no_progress(memory, issue_key, last_route) > 0:
            preferred = [route for route in preferred if route != last_route] + [last_route]
        return preferred

    @staticmethod
    def _pending_slice_ids(pending: Optional[PendingAction]) -> List[str]:
        if pending is None:
            return []
        return [str(s) for s in (pending.slice_ids or []) if s]

    def _can_request_slice(
        self,
        issue: Dict[str, Any],
        pending: Optional[PendingAction],
        *,
        has_segments: bool,
    ) -> bool:
        if not has_segments:
            return False
        if issue.get("source_slice_id") or issue.get("segment_id"):
            return True
        if self._pending_slice_ids(pending):
            return True
        return str(issue.get("issue_type") or issue.get("kind") or "").upper() in {"PEER_TIE", "RESOLUTION"}

    @staticmethod
    def _can_run_geo_synthesis(
        issue: Dict[str, Any],
        pending: Optional[PendingAction],
    ) -> bool:
        if pending and pending.capability == "generate":
            return True
        if issue.get("hyp_id"):
            return True
        return bool(issue.get("hyp_ids"))

    @staticmethod
    def _can_run_critic(
        issue: Dict[str, Any],
        pending: Optional[PendingAction],
        kind: str,
    ) -> bool:
        if pending and pending.capability == "criticize":
            return True
        if kind == "CYCLE":
            return True
        if kind == "FACTUAL":
            refute_id = issue.get("refute_obs_id") or issue.get("refute_id")
            supports = issue.get("compare_support_ids") or issue.get("support_obs_ids") or []
            return bool(refute_id and supports)
        if kind == "PEER_TIE":
            return len(issue.get("hyp_ids") or []) >= 2
        return False

    @staticmethod
    def _result_text(result: Any) -> str:
        """Normalize model output to raw text without AIMessage repr noise."""
        if isinstance(result, dict):
            return parse_agent_response(result)
        content = getattr(result, "content", None)
        if isinstance(content, list):
            parts: List[str] = []
            for item in content:
                if isinstance(item, str):
                    parts.append(item)
                elif isinstance(item, dict):
                    text = item.get("text")
                    if isinstance(text, str) and text.strip():
                        parts.append(text)
            return "\n".join(part for part in parts if part).strip()
        if content is None:
            return str(result or "")
        return str(content).strip()

    async def step(
        self,
        *,
        snapshot: Any,
        pending: Optional[PendingAction],
        graph_round: int,
        max_rounds: int,
        has_segments: bool,
        memory: Optional[Dict[str, Any]] = None,
        processed_history: Optional[List[Dict[str, Any]]] = None,
        audit_candidates: Optional[Dict[str, Any]] = None,
        hierarchical_constraints: Optional[Dict[str, Any]] = None,
        image_path: Optional[str] = None,
        config: Optional[Dict[str, Any]] = None,
    ) -> CSGAgentAction:
        """Select, validate, enrich, and record exactly one route action.

        The fallback policy is computed first so provider failures and budget
        guards remain executable. LLM output can only replace it after parsing
        and legal-action validation succeed.
        """
        fallback = self._policy_action(
            snapshot=snapshot,
            pending=pending,
            graph_round=graph_round,
            max_rounds=max_rounds,
            has_segments=has_segments,
            memory=memory,
            audit_candidates=audit_candidates,
        )
        decision_menu = self._decision_menu(
            snapshot=snapshot,
            pending=pending,
            graph_round=graph_round,
            max_rounds=max_rounds,
            has_segments=has_segments,
            memory=memory,
            audit_candidates=audit_candidates,
        )
        # Final validation requires at least one hypothesis.  In particular,
        # the uniform-random ablation must not be able to choose ``finalize``
        # from the first-round menu before the initial geo worker has produced
        # any candidates.
        has_hypotheses = bool(
            (getattr(snapshot, "ranking", None) or [])
            or (getattr(snapshot, "per_hypothesis", None) or {})
        )
        if has_segments and graph_round <= max_rounds and not has_hypotheses:
            legal = [
                str(route)
                for route in (decision_menu.get("legal_actions") or [])
                if route and route != ACTION_FINALIZE
            ]
            preferred = [
                str(route)
                for route in (decision_menu.get("preferred_actions") or [])
                if route and route != ACTION_FINALIZE
            ]
            if not legal:
                pending_route = (
                    self._from_pending(pending).route_action
                    if pending is not None
                    else ACTION_GEO_BOOTSTRAP
                )
                if pending_route == ACTION_FINALIZE:
                    pending_route = ACTION_GEO_BOOTSTRAP
                legal = [pending_route]
            decision_menu["legal_actions"] = self._dedupe_routes(legal)
            decision_menu["preferred_actions"] = self._dedupe_routes(
                preferred + decision_menu["legal_actions"]
            )
            if fallback.route_action == ACTION_FINALIZE:
                issues = (
                    getattr(snapshot, "open_issues", None)
                    or getattr(snapshot, "open_conflicts", [])
                    or []
                )
                issue = self.select_issue(issues, snapshot, memory=memory) or {}
                route = decision_menu["preferred_actions"][0]
                fallback = self._action_for_route(
                    route,
                    issue=issue,
                    kind=str(
                        issue.get("issue_type") or issue.get("kind") or ""
                    ).upper(),
                    pending=pending,
                )
        if not has_segments or graph_round > max_rounds:
            if graph_round > max_rounds:
                logger.info(
                    "[CSGIssueAgent] round-budget guard fired (graph_round=%s > max_rounds=%s) -> finalize, no LLM",
                    graph_round,
                    max_rounds,
                )
            self._record(snapshot, pending, fallback)
            return fallback

        if (
            self.action_selection_mode
            == SUPERVISOR_POLICY_UNIFORM_RANDOM_LEGAL
        ):
            action = self._uniform_random_legal_action(
                snapshot=snapshot,
                pending=pending,
                graph_round=graph_round,
                memory=memory,
                audit_candidates=audit_candidates,
                decision_menu=decision_menu,
            )
            self._record(snapshot, pending, action)
            return action

        from langchain_core.messages import HumanMessage, SystemMessage
        from osint_agents.utils.llm_invoke import ainvoke_with_retry
        from osint_agents.utils.models import langchain_llm

        text_content = json.dumps(
            self._brief(
                snapshot,
                pending,
                graph_round,
                max_rounds,
                has_segments,
                memory,
                processed_history,
                audit_candidates,
                hierarchical_constraints,
            ),
            ensure_ascii=False,
            indent=2,
        )

        human_parts = []
        if image_path and os.path.isfile(image_path):
            from osint_agents.utils.image_utils import prepare_image_for_locator
            try:
                img_url = prepare_image_for_locator(image_path)
                human_parts.append({"type": "image_url", "image_url": {"url": img_url}})
            except Exception as e:
                pass

        if human_parts:
            human_parts.append({"type": "text", "text": text_content})
            human_content = human_parts
        else:
            human_content = text_content

        system_prompt = _SYSTEM_PROMPT
        if audit_candidates is None:
            system_prompt += (
                "\nFor this controlled run, semantic Audit is disabled. Never "
                "select work_mode='semantic_audit', never invent an audit "
                "target, and use commit_decision only for a legal open-issue "
                "degradation shown in the decision menu."
            )
        messages = [
            SystemMessage(content=system_prompt),
            HumanMessage(content=human_content),
        ]
        action = fallback
        last_error = ""
        try:
            model = self.llm or langchain_llm
            for attempt in range(self.max_requeries + 1):
                result = await ainvoke_with_retry(
                    model,
                    messages,
                    config=config or {},
                    label=f"CSGIssueAgent-r{graph_round}-a{attempt}",
                )
                try:
                    candidate = self.action_sampler.parse_build_validate(
                        self._result_text(result),
                        pending=pending,
                        memory=memory,
                        legal_route_actions=decision_menu.get("legal_actions"),
                    )
                    if (
                        audit_candidates is None
                        and candidate.work_mode == "semantic_audit"
                    ):
                        raise OSINTAgentError(
                            "semantic Audit is disabled for this run"
                        )
                    issues = getattr(snapshot, "open_issues", None) or getattr(snapshot, "open_conflicts", []) or []
                    selected_issue = self._issue_by_key(issues, candidate.issue_key) or self._issue_by_key(issues, decision_menu.get("primary_issue_key")) or self.select_issue(issues, snapshot, memory=memory)
                    related_issues = self._issue_bundle(selected_issue, issues) if selected_issue else []
                    agenda = self._agenda_for_issue(selected_issue, related_issues=related_issues, memory=memory)
                    candidate.related_issue_keys = list(agenda.get("related_issue_keys") or [])
                    candidate.agenda_phase = str(agenda.get("phase") or "")
                    candidate.success_criteria = str(agenda.get("success_criteria") or "")
                    if candidate.work_mode == "semantic_audit" and not candidate.issue_key:
                        candidate.issue_key = self._audit_issue_key(candidate)
                    inspection = self.inspect(selected_issue, snapshot)
                    action = self._with_primitives(
                        candidate,
                        selected_issue,
                        inspection,
                        self._primitive_tail_for_action(candidate),
                    )
                    break
                except OSINTAgentError as err:
                    last_error = str(err)
                if attempt < self.max_requeries:
                    messages.append(
                        HumanMessage(
                            content=(
                                "Your previous response was not executable: "
                                f"{last_error}. Return ONLY valid JSON with route_action in "
                                f"{decision_menu.get('legal_actions')!r}."
                            )
                        )
                    )
        except Exception as exc:
            action = fallback
            action.source = "fallback"
            action.rationale = f"{action.rationale}; LLM decision failed: {exc}"
        if last_error and action is fallback:
            if pending:
                issues = getattr(snapshot, "open_issues", None) or getattr(snapshot, "open_conflicts", []) or []
                selected_issue = self._issue_by_key(issues, pending.triggered_by) or self.select_issue(issues, snapshot, memory=memory)
                inspection = self.inspect(selected_issue, snapshot)
                action = self._with_primitives(
                    self._from_pending(pending),
                    selected_issue,
                    inspection,
                    [self.request("slice" if pending.capability == "execute" else (pending.capability or "worker"), pending.to_dict())],
                )
                action.source = "fallback"
                action.rationale = f"{action.rationale}; requery failed: {last_error}"
            else:
                action.source = "fallback"
                action.rationale = f"{action.rationale}; requery failed: {last_error}"
        action.legal_actions = [str(x) for x in (decision_menu.get("legal_actions") or []) if x]
        action.preferred_actions = [str(x) for x in (decision_menu.get("preferred_actions") or []) if x]
        action.chosen_action = action.route_action
        action.chosen_by = action.source or "unknown"
        self._record(snapshot, pending, action)
        return action

    def _uniform_random_legal_action(
        self,
        *,
        snapshot: Any,
        pending: Optional[PendingAction],
        graph_round: int,
        memory: Optional[Dict[str, Any]],
        audit_candidates: Optional[Dict[str, Any]],
        decision_menu: Dict[str, Any],
    ) -> CSGAgentAction:
        """Build the executable action selected by the random-policy ablation."""
        legal = [
            str(action)
            for action in (decision_menu.get("legal_actions") or [])
            if action
        ]
        route = choose_uniform_legal_action(
            legal,
            seed=self.random_seed,
            run_key=self.random_run_key,
            graph_round=graph_round,
            decision_index=len(self.trajectory),
        )
        issues = (
            getattr(snapshot, "open_issues", None)
            or getattr(snapshot, "open_conflicts", [])
            or []
        )
        issue = (
            self._issue_by_key(issues, decision_menu.get("primary_issue_key"))
            or self.select_issue(issues, snapshot, memory=memory)
            or {}
        )
        related_issues = self._issue_bundle(issue, issues) if issue else []
        agenda = self._agenda_for_issue(
            issue or None,
            related_issues=related_issues,
            memory=memory,
        )
        kind = str(issue.get("issue_type") or issue.get("kind") or "").upper()

        # commit_decision can be legal because of a semantic Audit candidate
        # or because a repeatedly unresolved issue may be degraded. Preserve
        # that distinction so the selected route remains executable.
        action = None
        if route == ACTION_COMMIT_DECISION:
            action = self._audit_policy_action(audit_candidates)
        if action is None:
            action = self._action_for_route(
                route,
                issue=issue,
                kind=kind,
                pending=pending,
            )

        action.related_issue_keys = list(
            agenda.get("related_issue_keys") or []
        )
        action.agenda_phase = str(agenda.get("phase") or "")
        action.success_criteria = str(agenda.get("success_criteria") or "")
        action.source = SUPERVISOR_POLICY_UNIFORM_RANDOM_LEGAL
        action.rationale = (
            f"Uniform random selection from legal actions {sorted(set(legal))}: "
            f"{route}."
        )
        action.legal_actions = list(legal)
        action.preferred_actions = [
            str(value)
            for value in (decision_menu.get("preferred_actions") or [])
            if value
        ]
        action.chosen_action = route
        action.chosen_by = SUPERVISOR_POLICY_UNIFORM_RANDOM_LEGAL
        return self._with_primitives(
            action,
            issue or None,
            self.inspect(issue or None, snapshot),
            self._primitive_tail_for_action(action),
        )

    def _brief(
        self,
        snapshot: Any,
        pending: Optional[PendingAction],
        graph_round: int,
        max_rounds: int,
        has_segments: bool,
        memory: Optional[Dict[str, Any]],
        processed_history: Optional[List[Dict[str, Any]]],
        audit_candidates: Optional[Dict[str, Any]],
        hierarchical_constraints: Optional[Dict[str, Any]] = None,
    ) -> Dict[str, Any]:
        import copy
        
        # 1. Keep runtime memory bounded by removing large traces and duplicates.
        cleaned_memory = copy.deepcopy(memory) if memory else {}
        if "recent_turns" in cleaned_memory:
            for turn in cleaned_memory["recent_turns"]:
                if isinstance(turn, dict):
                    action = turn.get("action")
                    if isinstance(action, dict):
                        keep_keys = {
                            "route_action", "rationale", "capability", "strategy",
                            "decision_op", "work_mode", "issue_key", "issue_type",
                            "related_issue_keys", "target_edge", "target_node_id",
                            "audit_reason", "audit_verdict", "success_criteria", "agenda_phase"
                        }
                        turn["action"] = {k: v for k, v in action.items() if k in keep_keys}
                    turn.pop("primitive_trace", None)
                    turn.pop("batch_decisions", None)
                    
        # 2. Remove nested memory from processed history to avoid exponential
        #    prompt growth, and retain only decision-relevant action fields.
        cleaned_history = []
        for item in (processed_history or []):
            if not isinstance(item, dict):
                cleaned_history.append(item)
                continue
            item_copy = copy.deepcopy(item)
            content = item_copy.get("content")
            if isinstance(content, dict):
                content.pop("memory", None)
                action = content.get("action")
                if isinstance(action, dict):
                    keep_keys = {
                        "route_action", "rationale", "capability", "strategy",
                        "decision_op", "work_mode", "issue_key", "issue_type",
                        "related_issue_keys", "target_edge", "target_node_id",
                        "audit_reason", "audit_verdict", "success_criteria", "agenda_phase"
                    }
                    content["action"] = {k: v for k, v in action.items() if k in keep_keys}
                content.pop("primitive_trace", None)
                content.pop("batch_decisions", None)
            cleaned_history.append(item_copy)

        # 3. The model reasons over semantic_audit_view; keep a small candidate
        #    list as a structural index for replay/debugging.
        trimmed_audit_candidates = {"edges": [], "nodes": []}
        if isinstance(audit_candidates, dict):
            trimmed_audit_candidates["catalog_summary"] = audit_candidates.get("catalog_summary") or {}
            for key in ["edges", "nodes"]:
                candidates = audit_candidates.get(key) or []
                trimmed_list = []
                for cand in candidates[:5]:  # Bound prompt size while retaining context.
                    if not isinstance(cand, dict):
                        trimmed_list.append(cand)
                        continue
                    trimmed_cand = {
                        "candidate_id": cand.get("candidate_id"),
                        "candidate_type": cand.get("candidate_type"),
                        "score": cand.get("score"),
                        "suggested_action": cand.get("suggested_action"),
                        "why_flagged": cand.get("why_flagged"),
                        "target_edge": cand.get("target_edge") or {},
                        "target_node_id": cand.get("target_node_id") or "",
                        "related_issue_keys": cand.get("related_issue_keys") or [],
                    }
                    trimmed_list.append(trimmed_cand)
                trimmed_audit_candidates[key] = trimmed_list

        issues = getattr(snapshot, "open_issues", None) or getattr(snapshot, "open_conflicts", []) or []
        selected_issue, related_issues, agenda = self._issue_context(snapshot, memory=memory, pending=pending)
        inspection = self.inspect(selected_issue, snapshot)
        decision_menu = self._decision_menu(
            snapshot=snapshot,
            pending=pending,
            graph_round=graph_round,
            max_rounds=max_rounds,
            has_segments=has_segments,
            memory=memory,
            audit_candidates=audit_candidates,
        )
        
        policy_action_dict = self._policy_action(
            snapshot=snapshot,
            pending=pending,
            graph_round=graph_round,
            max_rounds=max_rounds,
            has_segments=has_segments,
            memory=memory,
            audit_candidates=audit_candidates,
        ).to_dict()
        if isinstance(policy_action_dict, dict):
            policy_action_dict.pop("primitive_trace", None)
            policy_action_dict.pop("batch_decisions", None)

        return {
            "role": "CSGIssueAgent",
            "round": graph_round,
            "max_rounds": max_rounds,
            "has_segments": has_segments,
            "agent_primitives": ["select_issue", "inspect", "request", "compare", "commit"],
            "allowed_route_actions": decision_menu["legal_actions"],
            "legal_actions": decision_menu["legal_actions"],
            "preferred_actions": decision_menu["preferred_actions"],
            "open_issues": issues[:10],
            "selected_issue": selected_issue,
            "related_issues": related_issues,
            "agenda": agenda,
            "inspection": inspection,
            "semantic_audit_view": self._semantic_audit_view(audit_candidates),
            "issue_queue": self._issue_queue(snapshot),
            "policy_suggested_action": policy_action_dict,
            "planner_hint": pending.to_dict() if pending and not is_planner_exhausted(pending) else None,
            "planner_exhausted": is_planner_exhausted(pending),
            "planner_exhausted_reason": decision_menu.get("planner_exhausted_reason") or None,
            "ranking_top": list(getattr(snapshot, "ranking", []) or [])[:8],
            "should_stop": bool(getattr(snapshot, "should_stop", False)),
            "stop_reason": getattr(snapshot, "stop_reason", ""),
            "phi_delta": getattr(snapshot, "phi_delta", None),
            "runtime_memory": cleaned_memory,
            "processed_history": cleaned_history,
            "audit_candidates": trimmed_audit_candidates,
            "hierarchical_constraints": dict(hierarchical_constraints or {}),
            "schema": {
                "route_action": "must be one of legal_actions",
                "capability": "generate|execute|criticize|commit|finalize",
                "work_mode": "issue|semantic_audit",
                "strategy": "initial_bootstrap|explore_gap|compare_evidence|resolve_cycle|refine_parent|accept_ambiguity|accept_depth_shortfall|mark_incomparable|audit_edge|audit_node|finalize",
                "decision_op": "accept_ambiguity|accept_depth_shortfall|mark_incomparable|deactivate_support|deactivate_refute|deactivate_dominance|retire_hypothesis, only for commit_decision",
                "issue_key": "open issue key",
                "issue_type": "FACTUAL|CYCLE|PEER_TIE|RESOLUTION|SEMANTIC_AUDIT",
                "related_issue_keys": [],
                "agenda_phase": "collect_obs|ground_candidates|compare|commit",
                "success_criteria": "what counts as useful progress this round",
                "target_slice_ids": [],
                "target_hyp_ids": [],
                "criticize_pairs": [["obs_a", "obs_b"]],
                "target_edge": {"source_id": "obs_x", "target_id": "hyp_y", "etype": "Supports|Refutes|Dominates"},
                "target_node_id": "hyp_x",
                "audit_verdict": "keep|remove, only when work_mode=semantic_audit",
                "audit_reason": "why the object is semantically unsound",
                "batch_decisions": (
                    "OPTIONAL, only for semantic_audit remove with an edge decision_op "
                    "(deactivate_support|deactivate_refute|deactivate_dominance). A list "
                    "of {target_edge:{source_id,target_id,etype}} for ALL same-type edges "
                    "to deactivate in one commit -- e.g. one non-discriminatory observation "
                    "supporting multiple peer hypotheses. decision_op/work_mode/audit_verdict "
                    "are inherited from the top level; set target_edge to the first member for "
                    "back-compat. Prefer one batch commit over repeated single-edge commits."
                ),
                "rationale": "short reason",
            },
        }

    @staticmethod
    def _trim_audit_candidate(candidate: Dict[str, Any]) -> Dict[str, Any]:
        local = dict(candidate.get("local_context") or {})
        
        # Keep only identity and status for nested hypothesis summaries.
        def _trim_hyp(h):
            if not isinstance(h, dict):
                return h
            return {
                "hyp_id": h.get("hyp_id"),
                "geo_path": h.get("geo_path"),
                "status": h.get("status")
            }
            
        # Keep only identity, semantics, and confidence for nested observations.
        def _trim_obs(o):
            if not isinstance(o, dict):
                return o
            return {
                "observation_id": o.get("observation_id"),
                "semantics": o.get("semantics"),
                "confidence_level": o.get("confidence_level")
            }

        peer_members = [_trim_hyp(h) for h in (local.get("peer_members") or [])[:6]]
        
        fanout = local.get("observation_fanout") or {}
        observation_fanout = {}
        if isinstance(fanout, dict):
            for k, v in fanout.items():
                if isinstance(v, list):
                    observation_fanout[k] = [_trim_hyp(h) for h in v[:6]]
                else:
                    observation_fanout[k] = v
                    
        trace = local.get("target_trace") or {}
        target_trace = {}
        if isinstance(trace, dict):
            for k, v in trace.items():
                if isinstance(v, list):
                    target_trace[k] = [_trim_obs(o) for o in v[:6]]
                else:
                    target_trace[k] = v

        return {
            "candidate_id": candidate.get("candidate_id"),
            "candidate_type": candidate.get("candidate_type"),
            "score": candidate.get("score"),
            "suggested_action": candidate.get("suggested_action"),
            "why_flagged": candidate.get("why_flagged"),
            "target_edge": candidate.get("target_edge") or {},
            "target_node_id": candidate.get("target_node_id") or "",
            "observation": candidate.get("observation"),
            "hypothesis": candidate.get("hypothesis"),
            "related_issue_keys": candidate.get("related_issue_keys") or [],
            "local_context": {
                "peer_group_key": local.get("peer_group_key"),
                "peer_members": peer_members,
                "observation_fanout": observation_fanout,
                "target_trace": target_trace,
                "parent": local.get("parent"),
                "children": list(local.get("children") or [])[:6],
            },
        }

    def _semantic_audit_view(
        self,
        audit_candidates: Optional[Dict[str, Any]],
    ) -> Dict[str, Any]:
        if not isinstance(audit_candidates, dict):
            return {"available": False, "top_candidates": [], "catalog_summary": {}}
        edge_candidates = [
            self._trim_audit_candidate(item)
            for item in (audit_candidates.get("edges") or [])
            if isinstance(item, dict)
        ]
        node_candidates = [
            self._trim_audit_candidate(item)
            for item in (audit_candidates.get("nodes") or [])
            if isinstance(item, dict)
        ]
        top_candidates = sorted(
            edge_candidates + node_candidates,
            key=lambda item: (
                -float(item.get("score") or 0.0),
                str(item.get("candidate_id") or ""),
            ),
        )[:6]
        return {
            "available": bool(top_candidates),
            "catalog_summary": audit_candidates.get("catalog_summary") or {},
            "policy_note": (
                "Suggested remove is heuristic only. Use the candidate's local "
                "evidence chain, peer-group context, and observation fanout to "
                "decide audit_verdict='keep' or 'remove'."
            ),
            "top_candidates": top_candidates,
            "audit_groups": self._audit_groups(edge_candidates),
        }

    @staticmethod
    def _audit_groups(edge_candidates: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
        """Group edge audit candidates by (source_id, etype, suggested_action).

        Groups with >= 2 members expose non-discriminatory observations that fan
        out to multiple peer hypotheses, so the agent can deactivate all of them
        in one batched commit_decision instead of one commit per edge.
        """
        groups: List[Dict[str, Any]] = []
        seen: set = set()
        ordered = sorted(
            edge_candidates,
            key=lambda item: (
                -float(item.get("score") or 0.0),
                str(item.get("candidate_id") or ""),
            ),
        )
        for cand in ordered:
            te = cand.get("target_edge") or {}
            gkey = (
                str(te.get("source_id") or ""),
                str(te.get("etype") or ""),
                str(cand.get("suggested_action") or ""),
            )
            if gkey in seen:
                continue
            seen.add(gkey)
            members = [
                m for m in edge_candidates
                if (
                    str((m.get("target_edge") or {}).get("source_id") or ""),
                    str((m.get("target_edge") or {}).get("etype") or ""),
                    str(m.get("suggested_action") or ""),
                ) == gkey
            ]
            if len(members) < 2:
                continue
            groups.append({
                "group_id": f"{gkey[1]}:{gkey[0]}:{gkey[2]}",
                "source_id": gkey[0],
                "etype": gkey[1],
                "decision_op": gkey[2],
                "member_count": len(members),
                "members": [
                    {
                        "target_id": str((m.get("target_edge") or {}).get("target_id") or ""),
                        "score": m.get("score"),
                        "why_flagged": m.get("why_flagged"),
                    }
                    for m in members
                ],
                "recommendation": (
                    "If this observation's cues are non-discriminative across the "
                    "peer group, emit ONE commit_decision with audit_verdict='remove' "
                    "and batch_decisions listing every member's target_edge rather "
                    "than one commit per edge."
                ),
            })
        return groups

    def _policy_action(
        self,
        *,
        snapshot: Any,
        pending: Optional[PendingAction],
        graph_round: int,
        max_rounds: int,
        has_segments: bool,
        memory: Optional[Dict[str, Any]] = None,
        audit_candidates: Optional[Dict[str, Any]] = None,
    ) -> CSGAgentAction:
        if not has_segments:
            return CSGAgentAction(ACTION_FINALIZE, "no segments produced", capability="finalize", stop=True, source="guard")
        if graph_round > max_rounds:
            logger.info(
                "[CSGIssueAgent] round-budget guard fired (graph_round=%s > max_rounds=%s) -> finalize, no LLM",
                graph_round,
                max_rounds,
            )
            return CSGAgentAction(ACTION_FINALIZE, "round budget exhausted", capability="finalize", stop=True, source="guard")
        if getattr(snapshot, "should_stop", False):
            action = CSGAgentAction(ACTION_FINALIZE, getattr(snapshot, "stop_reason", "") or "graph converged", capability="finalize", stop=True, source="engine")
            return self._with_primitives(action, None, self.inspect(None, snapshot), [])
        audit_action = self._audit_policy_action(audit_candidates)
        if audit_action is not None:
            return self._with_primitives(
                audit_action,
                None,
                {
                    "audit_target": audit_action.target_edge or {"node_id": audit_action.target_node_id},
                    "audit_reason": audit_action.audit_reason,
                },
                self._primitive_tail_for_action(audit_action),
            )
        issues = getattr(snapshot, "open_issues", None) or getattr(snapshot, "open_conflicts", []) or []
        issue, related_issues, agenda = self._issue_context(snapshot, memory=memory, pending=pending)
        issue = issue or {}
        inspection = self.inspect(issue, snapshot)
        kind = str(issue.get("issue_type") or issue.get("kind") or "").upper()
        if self._ambiguity_commit_allowed(memory, issue.get("key"), graph_round=graph_round, kind=kind):
            degraded = self._degraded_commit(issue, kind)
            if degraded:
                degraded.related_issue_keys = list(agenda.get("related_issue_keys") or [])
                degraded.agenda_phase = str(agenda.get("phase") or "")
                degraded.success_criteria = str(agenda.get("success_criteria") or "")
                return self._with_primitives(
                    degraded,
                    issue,
                    inspection,
                    [self.commit({"decision_op": degraded.decision_op, "issue_key": degraded.issue_key})],
                )
        decision_menu = self._decision_menu(
            snapshot=snapshot,
            pending=pending,
            graph_round=graph_round,
            max_rounds=max_rounds,
            has_segments=has_segments,
            memory=memory,
            audit_candidates=audit_candidates,
        )
        preferred = list(decision_menu.get("preferred_actions") or [])
        legal = list(decision_menu.get("legal_actions") or [])
        route = (preferred or legal or [ACTION_FINALIZE])[0]
        action = self._action_for_route(route, issue=issue, kind=kind, pending=pending)
        action.related_issue_keys = list(agenda.get("related_issue_keys") or [])
        action.agenda_phase = str(agenda.get("phase") or "")
        action.success_criteria = str(agenda.get("success_criteria") or "")
        return self._with_primitives(
            action,
            issue or None,
            inspection,
            self._primitive_tail_for_action(action),
        )

    def _action_for_route(
        self,
        route: str,
        *,
        issue: Dict[str, Any],
        kind: str,
        pending: Optional[PendingAction],
    ) -> CSGAgentAction:
        issue_key = issue.get("key")
        pending_target_hyp_ids = list(getattr(pending, "target_hyp_ids", None) or [])
        target_hyp_ids = pending_target_hyp_ids or [str(x) for x in (issue.get("hyp_ids") or []) if x]
        if route == ACTION_ASK_CRITIC:
            if kind == "FACTUAL":
                refute_id = issue.get("refute_obs_id") or issue.get("refute_id")
                pairs = [(str(s), str(refute_id)) for s in (issue.get("compare_support_ids") or []) if refute_id]
                return CSGAgentAction(
                    ACTION_ASK_CRITIC,
                    "FACTUAL: compare conflicting observations",
                    capability="criticize",
                    strategy="compare_evidence",
                    issue_key=issue_key,
                    issue_type=kind,
                    criticize_pairs=pairs,
                    source="issue_policy",
                )
            if kind == "CYCLE":
                return CSGAgentAction(
                    ACTION_ASK_CRITIC,
                    "CYCLE: repair dominance cycle",
                    capability="criticize",
                    strategy="resolve_cycle",
                    issue_key=issue_key,
                    issue_type=kind,
                    source="issue_policy",
                )
            if kind == "PEER_TIE":
                return CSGAgentAction(
                    ACTION_ASK_CRITIC,
                    "PEER_TIE: compare candidate hypotheses under current observations",
                    capability="criticize",
                    strategy="peer_compare",
                    issue_key=issue_key,
                    issue_type=kind,
                    peer_key=issue.get("peer_key"),
                    target_hyp_ids=target_hyp_ids,
                    source="issue_policy",
                )
        if route == ACTION_GEO_SYNTHESIS:
            parent_hyp_id = issue.get("hyp_id") or (pending.parent_hyp_id if pending else None)
            target_hyp_ids = [str(parent_hyp_id)] if parent_hyp_id else target_hyp_ids
            return CSGAgentAction(
                ACTION_GEO_SYNTHESIS,
                "Refine current hypotheses with accumulated observations",
                capability="generate",
                mode="refine",
                strategy="refine_parent",
                issue_key=issue_key,
                issue_type=kind,
                parent_hyp_id=str(parent_hyp_id) if parent_hyp_id else None,
                target_hyp_ids=target_hyp_ids,
                peer_key=issue.get("peer_key") or (pending.peer_key if pending else None),
                source="issue_policy",
            )
        if route == ACTION_ASK_SLICE:
            slice_ids = []
            sid = issue.get("source_slice_id") or issue.get("segment_id")
            if sid:
                slice_ids = [str(sid)]
            elif pending is not None and pending.slice_ids:
                slice_ids = [str(s) for s in pending.slice_ids if s]
            rationale = "Request additional slice observations for the active issue"
            strategy = "explore_gap"
            if kind == "FACTUAL":
                rationale = "FACTUAL: revisit slice evidence around the conflict"
                strategy = "resample_slice"
            elif kind == "PEER_TIE":
                rationale = "PEER_TIE: request discriminative visual evidence"
            elif kind == "RESOLUTION":
                rationale = "RESOLUTION: gather finer-grained local cues"
            return CSGAgentAction(
                ACTION_ASK_SLICE,
                rationale,
                capability="execute",
                strategy=strategy,
                issue_key=issue_key,
                issue_type=kind,
                peer_key=issue.get("peer_key"),
                target_slice_ids=slice_ids,
                target_hyp_ids=target_hyp_ids,
                missing_cue_types=list(issue.get("missing_cue_types") or []),
                source="issue_policy",
            )
        if route == ACTION_COMMIT_DECISION:
            degraded = self._degraded_commit(issue, kind)
            if degraded is not None:
                return degraded
        if route == ACTION_FINALIZE:
            return CSGAgentAction(
                ACTION_FINALIZE,
                "Supervisor selected finalize from the legal action menu",
                capability="finalize",
                issue_key=issue_key,
                issue_type=kind,
                stop=True,
                source="issue_policy",
            )
        if pending:
            return self._from_pending(pending)
        if route == ACTION_GEO_BOOTSTRAP:
            return CSGAgentAction(
                ACTION_GEO_BOOTSTRAP,
                "initial bootstrap",
                capability="generate",
                mode="initial",
                strategy="initial_bootstrap",
                source="bootstrap_policy",
            )
        return CSGAgentAction(
            ACTION_FINALIZE,
            "no executable legal action remained",
            capability="finalize",
            stop=True,
            source="fallback",
        )

    def _from_pending(self, pending: PendingAction) -> CSGAgentAction:
        if pending.capability == "criticize":
            return CSGAgentAction(ACTION_ASK_CRITIC, pending.intent or "criticize", capability="criticize", strategy=pending.intent or "criticize", issue_key=pending.triggered_by, criticize_pairs=list(pending.criticize_pairs), target_hyp_ids=list(pending.target_hyp_ids), related_issue_keys=list(pending.related_issue_keys), peer_key=pending.peer_key, agenda_phase=pending.phase, success_criteria=pending.success_criteria, source="planner_hint")
        if pending.capability == "execute":
            return CSGAgentAction(ACTION_ASK_SLICE, pending.intent or "execute", capability="execute", strategy=pending.intent or "execute", issue_key=pending.triggered_by, target_slice_ids=list(pending.slice_ids), target_hyp_ids=list(pending.target_hyp_ids), related_issue_keys=list(pending.related_issue_keys), missing_cue_types=list(pending.missing_cue_types), peer_key=pending.peer_key, agenda_phase=pending.phase, success_criteria=pending.success_criteria, source="planner_hint")
        if pending.capability == "generate":
            route = ACTION_GEO_SYNTHESIS if pending.mode == "refine" else ACTION_GEO_BOOTSTRAP
            return CSGAgentAction(route, pending.intent or "generate", capability="generate", mode=pending.mode or "initial", strategy="refine_parent" if pending.mode == "refine" else "initial_bootstrap", issue_key=pending.triggered_by, parent_hyp_id=pending.parent_hyp_id, target_hyp_ids=list(pending.target_hyp_ids), related_issue_keys=list(pending.related_issue_keys), peer_key=pending.peer_key, agenda_phase=pending.phase, success_criteria=pending.success_criteria, source="planner_hint")
        return CSGAgentAction(ACTION_FINALIZE, "planner finalized", capability="finalize", stop=True, source="planner_hint")

    def _with_primitives(
        self,
        action: CSGAgentAction,
        issue: Optional[Dict[str, Any]],
        inspection: Dict[str, Any],
        tail: List[Dict[str, Any]],
    ) -> CSGAgentAction:
        action.selected_issue = dict(issue or {})
        action.inspection = dict(inspection or {})
        if not action.worker_request:
            for entry in tail:
                if "worker" in entry and "query" in entry:
                    action.worker_request = entry
                    break
        trace = [
            {"primitive": "select_issue", "issue_key": (issue or {}).get("key")},
            {"primitive": "inspect", "inspection": inspection},
        ]
        if action.related_issue_keys:
            trace.append({"primitive": "bundle", "related_issue_keys": list(action.related_issue_keys)})
        for entry in tail:
            if "worker" in entry:
                trace.append({"primitive": "request", **entry})
            elif "comparison_type" in entry:
                trace.append({"primitive": "compare", **entry})
            elif "decision" in entry:
                trace.append({"primitive": "commit", **entry})
            else:
                trace.append(entry)
        action.primitive_trace = trace
        return action

    def _primitive_tail_for_action(self, action: CSGAgentAction) -> List[Dict[str, Any]]:
        if action.route_action == ACTION_ASK_SLICE:
            return [self.request("slice", {"slice_ids": action.target_slice_ids, "missing_cue_types": action.missing_cue_types, "target_hyp_ids": action.target_hyp_ids, "related_issue_keys": action.related_issue_keys, "phase": action.agenda_phase, "success_criteria": action.success_criteria})]
        if action.route_action in (ACTION_GEO_BOOTSTRAP, ACTION_GEO_SYNTHESIS):
            return [self.request("geo", {"mode": action.mode or "initial", "parent_hyp_id": action.parent_hyp_id, "target_hyp_ids": action.target_hyp_ids, "peer_key": action.peer_key, "related_issue_keys": action.related_issue_keys, "phase": action.agenda_phase, "success_criteria": action.success_criteria})]
        if action.route_action == ACTION_ASK_CRITIC:
            tail: List[Dict[str, Any]] = []
            if action.criticize_pairs:
                tail.append(self.compare(action.criticize_pairs[0][0], action.criticize_pairs[0][1]))
            critic_query: Dict[str, Any] = {"criticize_pairs": action.criticize_pairs}
            if str(action.issue_type or "").upper() == "CYCLE":
                critic_query["cycle_id"] = action.issue_key
            if str(action.issue_type or "").upper() == "PEER_TIE":
                critic_query["target_hyp_ids"] = list(action.target_hyp_ids or [])
                critic_query["peer_key"] = action.peer_key
            critic_query["related_issue_keys"] = list(action.related_issue_keys or [])
            critic_query["phase"] = action.agenda_phase
            critic_query["success_criteria"] = action.success_criteria
            tail.append(self.request("critic", critic_query))
            return tail
        if action.route_action == ACTION_COMMIT_DECISION:
            decision = {
                "decision_op": action.decision_op,
                "issue_key": action.issue_key,
                "target_edge": action.target_edge,
                "target_node_id": action.target_node_id,
                "audit_verdict": action.audit_verdict,
                "audit_reason": action.audit_reason,
                "work_mode": action.work_mode,
            }
            if action.batch_decisions:
                decision["batch_decisions"] = action.batch_decisions
                decision["batch_count"] = len(action.batch_decisions)
            return [self.commit(decision)]
        if action.route_action == ACTION_FINALIZE:
            return [self.commit({"decision_op": "finalize", "issue_key": action.issue_key})]
        return []

    @staticmethod
    def _issue_by_key(
        issues: List[Dict[str, Any]],
        issue_key: Optional[str],
    ) -> Optional[Dict[str, Any]]:
        if not issue_key:
            return None
        for issue in issues:
            if issue.get("key") == issue_key:
                return issue
        return None

    def _degraded_commit(self, issue: Dict[str, Any], kind: str) -> Optional[CSGAgentAction]:
        if kind == "PEER_TIE":
            return CSGAgentAction(ACTION_COMMIT_DECISION, "accept peer ambiguity after repeated no-progress attempts", capability="commit", strategy="accept_ambiguity", decision_op="accept_ambiguity", issue_key=issue.get("key"), issue_type=kind, peer_key=issue.get("peer_key"), alternatives=[str(x) for x in (issue.get("hyp_ids") or [])], source="issue_policy")
        if kind == "RESOLUTION":
            return CSGAgentAction(ACTION_COMMIT_DECISION, "accept depth shortfall after repeated no-progress attempts", capability="commit", strategy="accept_depth_shortfall", decision_op="accept_depth_shortfall", issue_key=issue.get("key"), issue_type=kind, parent_hyp_id=issue.get("hyp_id"), target_hyp_ids=[issue.get("hyp_id")] if issue.get("hyp_id") else [], actual_depth=issue.get("actual_depth"), target_depth=issue.get("target_depth"), source="issue_policy")
        if kind == "FACTUAL":
            refute_id = issue.get("refute_obs_id") or issue.get("refute_id")
            supports = issue.get("support_obs_ids") or issue.get("compare_support_ids") or []
            if refute_id and supports:
                return CSGAgentAction(ACTION_COMMIT_DECISION, "mark factual pair incomparable after repeated no-progress attempts", capability="commit", strategy="mark_incomparable", decision_op="mark_incomparable", issue_key=issue.get("key"), issue_type=kind, criticize_pairs=[(str(supports[0]), str(refute_id))], source="issue_policy")
        return None

    @staticmethod
    def _top_audit_candidate(audit_candidates: Optional[Dict[str, Any]]) -> Optional[Dict[str, Any]]:
        if not isinstance(audit_candidates, dict):
            return None
        pool: List[Dict[str, Any]] = []
        for key in ("edges", "nodes"):
            vals = audit_candidates.get(key) or []
            if isinstance(vals, list):
                pool.extend(v for v in vals if isinstance(v, dict))
        if not pool:
            return None
        pool.sort(
            key=lambda item: (
                -float(item.get("score") or 0.0),
                str(item.get("candidate_id") or ""),
            )
        )
        return pool[0]

    def _audit_policy_action(
        self,
        audit_candidates: Optional[Dict[str, Any]],
    ) -> Optional[CSGAgentAction]:
        """Build an executable automatic audit action when policy is decisive.

        Automatic batches are intentionally homogeneous. A batch may contain
        several edge deactivations of the same operation and edge type, but a
        hypothesis retirement is emitted as a standalone action. This keeps
        the action schema, GraphEditOp conversion, and audit trace aligned.
        """
        if not isinstance(audit_candidates, dict):
            return None

        pool: List[Dict[str, Any]] = []
        for key in ("edges", "nodes"):
            vals = audit_candidates.get(key) or []
            if isinstance(vals, list):
                pool.extend(v for v in vals if isinstance(v, dict))

        high_priority = [c for c in pool if float(c.get("score") or 0.0) >= 80]
        if not high_priority:
            return None

        high_priority.sort(
            key=lambda item: (
                -float(item.get("score") or 0.0),
                str(item.get("candidate_id") or ""),
            )
        )

        top = high_priority[0]
        top_type = str(top.get("candidate_type") or "")
        top_edge = dict(top.get("target_edge") or {})
        top_decision_op = str(top.get("suggested_action") or "").strip()
        edge_ops = {
            "deactivate_support",
            "deactivate_refute",
            "deactivate_dominance",
        }
        selected = [top]
        if top_type == "edge" and top_decision_op in edge_ops:
            top_etype = str(top_edge.get("etype") or "")
            selected = [
                candidate
                for candidate in high_priority
                if str(candidate.get("candidate_type") or "") == "edge"
                and str(candidate.get("suggested_action") or "").strip()
                == top_decision_op
                and str((candidate.get("target_edge") or {}).get("etype") or "")
                == top_etype
            ]

        sub_actions: List[Dict[str, Any]] = []
        for candidate in selected:
            c_type = str(candidate.get("candidate_type") or "")
            rationale = str(
                candidate.get("rationale")
                or candidate.get("why_flagged")
                or "semantic audit candidate"
            )[:600]
            if c_type == "edge":
                edge = dict(candidate.get("target_edge") or {})
                decision_op = str(candidate.get("suggested_action") or "").strip()
                if decision_op in edge_ops:
                    sub_actions.append(
                        {
                            "route_action": ACTION_COMMIT_DECISION,
                            "rationale": rationale,
                            "capability": "commit",
                            "strategy": "audit_edge",
                            "decision_op": decision_op,
                            "work_mode": "semantic_audit",
                            "audit_verdict": "remove",
                            "issue_type": "SEMANTIC_AUDIT",
                            "issue_key": self._audit_issue_key_from_parts(edge=edge),
                            "target_edge": edge,
                            "audit_reason": str(
                                candidate.get("why_flagged") or rationale
                            )[:400],
                        }
                    )
            elif c_type == "node":
                target_node_id = str(candidate.get("target_node_id") or "")
                if target_node_id:
                    sub_actions.append(
                        {
                            "route_action": ACTION_COMMIT_DECISION,
                            "rationale": rationale,
                            "capability": "commit",
                            "strategy": "audit_node",
                            "decision_op": "retire_hypothesis",
                            "work_mode": "semantic_audit",
                            "audit_verdict": "remove",
                            "issue_type": "SEMANTIC_AUDIT",
                            "issue_key": f"audit:node:{target_node_id}",
                            "target_node_id": target_node_id,
                            "audit_reason": str(
                                candidate.get("why_flagged") or rationale
                            )[:400],
                        }
                    )

        if not sub_actions:
            return None

        first_sub = sub_actions[0]
        return CSGAgentAction(
            route_action=ACTION_COMMIT_DECISION,
            rationale=(
                f"Executing semantic audit on {len(sub_actions)} "
                f"homogeneous candidate(s)."
            ),
            capability="commit",
            strategy="batch_audit",
            work_mode="semantic_audit",
            issue_type="SEMANTIC_AUDIT",
            source="audit_policy",
            batch_decisions=sub_actions,
            # Backwards compatibility fields populated from first sub-action
            decision_op=first_sub.get("decision_op", ""),
            target_edge=first_sub.get("target_edge", {}),
            target_node_id=first_sub.get("target_node_id", ""),
            audit_reason=first_sub.get("audit_reason", ""),
            audit_verdict="remove",
        )

    @staticmethod
    def _audit_issue_key_from_parts(*, edge: Optional[Dict[str, Any]] = None) -> str:
        edge = edge or {}
        base = "audit:edge:{etype}:{src}:{tgt}".format(
            etype=str(edge.get("etype") or "unknown"),
            src=str(edge.get("source_id") or ""),
            tgt=str(edge.get("target_id") or ""),
        )
        # Disambiguate Dominates edges that share (src,tgt) but differ by
        # dominance_type or induced_by_obs context.
        if str(edge.get("etype") or "") == "Dominates":
            dom = str(edge.get("dominance_type") or "")
            induced = str(edge.get("induced_by_obs") or "")
            base = f"{base}:{dom or 'all'}:{induced or 'none'}"
        return base

    def _audit_issue_key(self, action: CSGAgentAction) -> str:
        if action.target_edge:
            return self._audit_issue_key_from_parts(edge=action.target_edge)
        if action.target_node_id:
            return f"audit:node:{action.target_node_id}"
        return "audit:unknown"

    @staticmethod
    def _no_progress(memory: Optional[Dict[str, Any]], issue_key: Any) -> int:
        if not memory or not issue_key:
            return 0
        for item in memory.get("no_progress_issues") or []:
            if item.get("issue_key") == issue_key:
                return int(item.get("count") or 0)
        return 0

    @staticmethod
    def _route_no_progress(
        memory: Optional[Dict[str, Any]],
        issue_key: Any,
        route_action: str,
    ) -> int:
        if not memory or not issue_key or not route_action:
            return 0
        for item in memory.get("no_progress_routes") or []:
            if item.get("issue_key") == issue_key and item.get("route_action") == route_action:
                return int(item.get("count") or 0)
        return 0

    @staticmethod
    def _last_route_for_issue(
        memory: Optional[Dict[str, Any]],
        issue_key: Any,
    ) -> str:
        if not memory or not issue_key:
            return ""
        recent_turns = list(memory.get("recent_turns") or [])
        for turn in reversed(recent_turns):
            action = turn.get("action") or {}
            if action.get("issue_key") == issue_key:
                return str(action.get("route_action") or "")
        return ""

    def _should_degrade_issue(
        self,
        memory: Optional[Dict[str, Any]],
        issue_key: Any,
    ) -> bool:
        count = self._no_progress(memory, issue_key)
        if count < 3:
            return False
        routes = {
            str(item.get("route_action") or "")
            for item in (memory or {}).get("no_progress_routes") or []
            if item.get("issue_key") == issue_key and int(item.get("count") or 0) > 0
        }
        return count >= 4 or len(routes) >= 2

    def _ambiguity_commit_allowed(
        self,
        memory: Optional[Dict[str, Any]],
        issue_key: Any,
        *,
        graph_round: int,
        kind: str,
    ) -> bool:
        """Gate for give-up commits (accept_ambiguity / accept_depth_shortfall).

        These commits resolve an issue by accepting the current ambiguity or
        depth shortfall rather than continuing to fight, so they must not be
        offered at the start of a run.  Require the usual no-progress
        degradation AND a minimum round budget AND at least one
        ``geo_synthesis`` attempt for the issue -- i.e. the agent must actually
        have tried to refine toward the target depth before it is allowed to
        give up and accept ambiguity.  Other kinds (FACTUAL, CYCLE) keep the
        plain degradation rule, since their degraded commits
        (mark_incomparable) are not ambiguity acceptances.
        """
        if kind not in ("PEER_TIE", "RESOLUTION"):
            return self._should_degrade_issue(memory, issue_key)
        if not self._should_degrade_issue(memory, issue_key):
            return False
        if graph_round < MIN_ROUNDS_BEFORE_AMBIGUITY_COMMIT:
            return False
        if self._route_attempts(memory, issue_key).get(ACTION_GEO_SYNTHESIS, 0) < 1:
            return False
        return True

    def _issue_queue(self, snapshot: Any) -> List[Dict[str, Any]]:
        issues = getattr(snapshot, "open_issues", None) or getattr(snapshot, "open_conflicts", []) or []
        out = []
        for idx, issue in enumerate(issues):
            kind = str(issue.get("issue_type") or issue.get("kind") or "").upper()
            out.append({"priority": ISSUE_PRIORITY.get(kind, 99), "index": idx, "key": issue.get("key"), "issue_type": kind, "raw": issue})
        return sorted(out, key=lambda x: (x["priority"], x["index"]))

    def _record(self, snapshot: Any, pending: Optional[PendingAction], action: CSGAgentAction) -> None:
        self.trajectory.append(
            {
                "round": getattr(snapshot, "round", 0),
                "ranking_top": list(getattr(snapshot, "ranking", []) or [])[:5],
                "open_issues": (getattr(snapshot, "open_issues", None) or getattr(snapshot, "open_conflicts", []) or [])[:6],
                "planner_hint": pending.to_dict() if pending else None,
                "legal_actions": list(action.legal_actions or []),
                "preferred_actions": list(action.preferred_actions or []),
                "chosen_action": action.chosen_action or action.route_action,
                "chosen_by": action.chosen_by or action.source,
                "agenda_phase": action.agenda_phase,
                "success_criteria": action.success_criteria,
                "related_issue_keys": list(action.related_issue_keys or []),
                "action": action.to_dict(),
            }
        )


_SYSTEM_PROMPT = """You are the single subject Agent controlling a Cognitive State Graph.
Geo, Slice, Vision, and Critic are workers only. You must choose exactly one next
action from the observed GraphSnapshot and runtime memory. Follow the primitives:
select_issue -> inspect -> request/compare -> commit.
You may also run semantic audit on an existing edge or hypothesis even when no open
issue directly requires it. In semantic audit mode, judge whether the object's
inference logic is semantically rigorous and proportionate. A search hit for another
place with a similar name may weakly support that place, but does NOT automatically
refute an existing hypothesis. If audit_verdict='remove', you must use
route_action='commit_decision' with a semantic-audit decision_op that deactivates
or retires the object. If audit_verdict='keep', return to a normal issue route
such as ask_slice / geo_synthesis / ask_critic instead of forcing a commit.
Use semantic_audit_view as the dedicated audit workspace: inspect the target
object, its local evidence chain, peer-group context, and observation fanout
before deciding keep/remove.
When an observation's cues are non-discriminative and it supports (or refutes)
multiple peer hypotheses, emit a single commit_decision with
audit_verdict='remove' and batch_decisions listing every same-type target_edge
(see semantic_audit_view.audit_groups), rather than one commit per edge.
Prefer deactivation/retirement over destructive deletion. Return only JSON
matching the provided schema. Obey hierarchical_constraints: when its scope is
frontier_and_descendants_only, Geo Synthesis must not target an ancestor or a
sibling branch, although Slice and Critic may still inspect global evidence.
Never invent route_action names."""
