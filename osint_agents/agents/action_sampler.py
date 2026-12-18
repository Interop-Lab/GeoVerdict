"""Action sampling/parsing/validation for CSG subject-agent actions."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Callable, Dict, List, Optional, Tuple

from osint_agents.exceptions import ActionFormatError, BlockedActionError
from osint_agents.graph.messages import (
    ACTION_ASK_CRITIC,
    ACTION_ASK_SLICE,
    ACTION_COMMIT_DECISION,
    ACTION_FINALIZE,
    ACTION_GEO_BOOTSTRAP,
    ACTION_GEO_SYNTHESIS,
)
from osint_agents.utils.json_utils import safe_json_loads_from_text


LEGAL_ROUTE_ACTIONS = {
    ACTION_GEO_BOOTSTRAP,
    ACTION_ASK_SLICE,
    ACTION_GEO_SYNTHESIS,
    ACTION_ASK_CRITIC,
    ACTION_COMMIT_DECISION,
    ACTION_FINALIZE,
}

SEMANTIC_AUDIT_DECISION_OPS = {
    "deactivate_support",
    "deactivate_refute",
    "deactivate_dominance",
    "retire_hypothesis",
}

SEMANTIC_AUDIT_VERDICTS = {"keep", "remove"}


@dataclass
class ActionValidationResult:
    ok: bool
    errors: List[str] = field(default_factory=list)
    warnings: List[str] = field(default_factory=list)


@dataclass
class CSGActionSampler:
    """Parser and validator at the subject-agent execution boundary.

    ``action_factory`` is injected to avoid circular imports with
    ``CSGAgentAction``. The validator is the last boundary before a selected
    action is handed to ``SupervisorRunner``.
    """

    action_factory: Callable[..., Any]

    def parse(self, text: str) -> Dict[str, Any]:
        """Parse a model response into one JSON action object."""
        parsed = safe_json_loads_from_text(text, attempt_repair=True)
        if not isinstance(parsed, dict):
            raise ActionFormatError("action response is not a JSON object")
        return parsed

    def build_action(self, parsed: Dict[str, Any]) -> Any:
        """Normalize aliases and compact/full audit batch forms."""
        route = str(parsed.get("route_action") or parsed.get("action") or "").strip()
        pairs: List[Tuple[str, str]] = []
        for pair in parsed.get("criticize_pairs") or []:
            if isinstance(pair, (list, tuple)) and len(pair) >= 2:
                pairs.append((str(pair[0]), str(pair[1])))
        target_edge = dict(parsed.get("target_edge") or {})

        # batch_decisions: semantic_audit remove may list several same-type
        # target_edges (e.g. one non-discriminatory observation supporting
        # multiple peer hypotheses) to deactivate in a single commit. Two sub
        # forms are accepted:
        #   * compact (LLM): each item is/contains a target_edge; shared fields
        #     (decision_op/work_mode/audit_verdict/...) are inherited from the
        #     top-level action and expanded into a full sub-action dict.
        #   * full (audit policy): each item already carries decision_op/
        #     route_action and is kept as-is.
        batch_decisions: List[Dict[str, Any]] = []
        for item in (parsed.get("batch_decisions") or []):
            if not isinstance(item, dict):
                continue
            if item.get("decision_op") or item.get("route_action"):
                batch_decisions.append(item)
                continue
            sub_edge = dict(item.get("target_edge") or item)
            if not sub_edge.get("etype") and target_edge.get("etype"):
                sub_edge["etype"] = target_edge["etype"]
            batch_decisions.append({
                "route_action": route or ACTION_COMMIT_DECISION,
                "rationale": str(parsed.get("rationale") or "agent decision")[:400],
                "capability": "commit",
                "strategy": "batch_audit",
                "decision_op": str(parsed.get("decision_op") or ""),
                "work_mode": str(parsed.get("work_mode") or ""),
                "audit_verdict": str(parsed.get("audit_verdict") or "").strip().lower(),
                "issue_type": parsed.get("issue_type") or "SEMANTIC_AUDIT",
                "issue_key": item.get("issue_key") or parsed.get("issue_key"),
                "target_edge": sub_edge,
                "audit_reason": str(item.get("audit_reason") or parsed.get("audit_reason") or "")[:400],
            })
        # Back-compat: when batching, populate the top-level target_edge from
        # the first sub so legacy single-edge validators/traces still work.
        if batch_decisions and not target_edge:
            target_edge = dict(batch_decisions[0].get("target_edge") or {})

        return self.action_factory(
            route_action=route,
            rationale=str(parsed.get("rationale") or "agent decision")[:600],
            capability=str(parsed.get("capability") or ""),
            strategy=str(parsed.get("strategy") or ""),
            expected_effect=str(parsed.get("expected_effect") or "")[:400],
            decision_op=str(parsed.get("decision_op") or ""),
            mode=str(parsed.get("mode") or ""),
            work_mode=str(parsed.get("work_mode") or ""),
            issue_key=parsed.get("issue_key"),
            issue_type=parsed.get("issue_type"),
            related_issue_keys=[str(x) for x in (parsed.get("related_issue_keys") or []) if x],
            agenda_phase=str(parsed.get("agenda_phase") or parsed.get("phase") or ""),
            success_criteria=str(parsed.get("success_criteria") or "")[:400],
            peer_key=parsed.get("peer_key"),
            alternatives=[str(x) for x in (parsed.get("alternatives") or []) if x],
            target_slice_ids=[str(x) for x in (parsed.get("target_slice_ids") or []) if x],
            target_hyp_ids=[str(x) for x in (parsed.get("target_hyp_ids") or []) if x],
            parent_hyp_id=str(parsed.get("parent_hyp_id")) if parsed.get("parent_hyp_id") else None,
            criticize_pairs=pairs,
            missing_cue_types=[str(x) for x in (parsed.get("missing_cue_types") or []) if x],
            actual_depth=parsed.get("actual_depth"),
            target_depth=parsed.get("target_depth"),
            action_value=parsed.get("action_value"),
            target_edge=target_edge,
            target_node_id=str(parsed.get("target_node_id") or ""),
            audit_verdict=str(parsed.get("audit_verdict") or "").strip().lower(),
            audit_reason=str(parsed.get("audit_reason") or "")[:400],
            needs_critic_review=bool(parsed.get("needs_critic_review")),
            stop=bool(parsed.get("stop")) or route == ACTION_FINALIZE,
            batch_decisions=batch_decisions,
            source="llm",
        )

    def validate(
        self,
        action: Any,
        *,
        pending: Any = None,
        memory: Optional[Dict[str, Any]] = None,
        legal_route_actions: Optional[List[str]] = None,
    ) -> ActionValidationResult:
        """Validate route legality, role constraints, and audit structure."""
        route = getattr(action, "route_action", "")
        work_mode = str(getattr(action, "work_mode", "") or "").strip().lower()
        decision_op = str(getattr(action, "decision_op", "") or "").strip()
        audit_verdict = str(getattr(action, "audit_verdict", "") or "").strip().lower()
        errors: List[str] = []
        warnings: List[str] = []
        if route not in LEGAL_ROUTE_ACTIONS:
            errors.append(f"illegal route_action={route!r}")
        if legal_route_actions is not None and route not in set(legal_route_actions):
            errors.append(
                f"route_action={route!r} not in legal_actions={list(legal_route_actions)!r}"
            )
        if route == ACTION_ASK_CRITIC and not getattr(action, "criticize_pairs", None):
            issue_type = str(getattr(action, "issue_type", "") or "").upper()
            strategy = str(getattr(action, "strategy", "") or "").strip().lower()
            peer_targets = list(getattr(action, "target_hyp_ids", None) or [])
            is_structured_critic_mode = (
                issue_type in {"CYCLE", "PEER_TIE"}
                or strategy in {"resolve_cycle", "peer_compare", "peer_tie_review"}
                or len(peer_targets) >= 2
            )
            if not is_structured_critic_mode and not (pending and getattr(pending, "criticize_pairs", None)):
                errors.append("ask_critic requires criticize_pairs")
        if route == ACTION_COMMIT_DECISION and not decision_op:
            errors.append("commit_decision requires decision_op")
        if work_mode and work_mode not in {"issue", "semantic_audit"}:
            errors.append(f"unknown work_mode={work_mode!r}")
        if audit_verdict and work_mode != "semantic_audit":
            errors.append("audit_verdict requires work_mode='semantic_audit'")
        if work_mode == "semantic_audit":
            if audit_verdict not in SEMANTIC_AUDIT_VERDICTS:
                errors.append(
                    "semantic_audit requires audit_verdict in "
                    f"{sorted(SEMANTIC_AUDIT_VERDICTS)!r}"
                )
            elif audit_verdict == "remove":
                if route != ACTION_COMMIT_DECISION:
                    errors.append(
                        "semantic_audit remove requires route_action='commit_decision'"
                    )
                if decision_op not in SEMANTIC_AUDIT_DECISION_OPS:
                    errors.append(
                        "semantic_audit remove requires decision_op in "
                        f"{sorted(SEMANTIC_AUDIT_DECISION_OPS)!r}"
                    )
                edge_ops = {
                    "deactivate_support",
                    "deactivate_refute",
                    "deactivate_dominance",
                }
                batch = list(getattr(action, "batch_decisions", None) or [])
                if batch:
                    # Batch deactivation only applies to same-type edge ops;
                    # validate each sub's target_edge individually. The single
                    # top-level target_edge is just the first sub (populated for
                    # back-compat), so it is not re-validated here.
                    if decision_op not in edge_ops:
                        errors.append(
                            "batch_decisions only supports edge decision_ops "
                            f"(deactivate_support/refute/dominance), not {decision_op!r}"
                        )
                    expected_etype = {
                        "deactivate_support": "Supports",
                        "deactivate_refute": "Refutes",
                        "deactivate_dominance": "Dominates",
                    }.get(decision_op)
                    for i, sub in enumerate(batch):
                        if not isinstance(sub, dict):
                            errors.append(f"batch_decisions[{i}] must be an object")
                            continue
                        sub_op = str(sub.get("decision_op") or "").strip()
                        if sub_op != decision_op:
                            errors.append(
                                f"batch_decisions[{i}] decision_op={sub_op!r} "
                                f"must match top-level {decision_op!r}"
                            )
                        sub_mode = str(sub.get("work_mode") or "").strip().lower()
                        if sub_mode and sub_mode != "semantic_audit":
                            errors.append(
                                f"batch_decisions[{i}] work_mode must be semantic_audit"
                            )
                        sub_verdict = str(sub.get("audit_verdict") or "").strip().lower()
                        if sub_verdict and sub_verdict != "remove":
                            errors.append(
                                f"batch_decisions[{i}] audit_verdict must be remove"
                            )
                        te = sub.get("target_edge") or {}
                        if not isinstance(te, dict):
                            errors.append(f"batch_decisions[{i}].target_edge must be an object")
                            continue
                        if not te.get("source_id") or not te.get("target_id") or not te.get("etype"):
                            errors.append(
                                f"batch_decisions[{i}] requires target_edge with "
                                "source_id, target_id, and etype"
                            )
                        elif expected_etype and te.get("etype") != expected_etype:
                            errors.append(
                                f"batch_decisions[{i}] target_edge.etype={te.get('etype')!r} "
                                f"must be {expected_etype!r} for {decision_op!r}"
                            )
                elif decision_op in edge_ops:
                    edge = getattr(action, "target_edge", None) or {}
                    if not edge.get("source_id") or not edge.get("target_id") or not edge.get("etype"):
                        errors.append(
                            "semantic_audit edge decision requires target_edge with "
                            "source_id, target_id, and etype"
                        )
                if decision_op == "retire_hypothesis" and not getattr(action, "target_node_id", ""):
                    errors.append(
                        "semantic_audit retire_hypothesis requires target_node_id"
                    )
            elif audit_verdict == "keep":
                if route in {ACTION_COMMIT_DECISION, ACTION_FINALIZE}:
                    errors.append(
                        "semantic_audit keep must return to a normal issue route, not commit/finalize"
                    )
                if decision_op:
                    errors.append(
                        "semantic_audit keep must not provide decision_op"
                    )
        blocked = _blocked(memory, action)
        if blocked:
            errors.append(f"action is blocked by runtime memory: {blocked}")
        return ActionValidationResult(ok=not errors, errors=errors, warnings=warnings)

    def parse_build_validate(
        self,
        text: str,
        *,
        pending: Any = None,
        memory: Optional[Dict[str, Any]] = None,
        legal_route_actions: Optional[List[str]] = None,
    ) -> Any:
        action = self.build_action(self.parse(text))
        result = self.validate(
            action,
            pending=pending,
            memory=memory,
            legal_route_actions=legal_route_actions,
        )
        if not result.ok:
            raise BlockedActionError("; ".join(result.errors))
        return action


def _blocked(memory: Optional[Dict[str, Any]], action: Any) -> str:
    if not memory:
        return ""
    data = action.to_dict() if hasattr(action, "to_dict") else getattr(action, "__dict__", {})
    for blocked in memory.get("blocked_actions") or []:
        if blocked.get("issue_key") != data.get("issue_key"):
            continue
        if blocked.get("route_action") != data.get("route_action"):
            continue
        if blocked.get("strategy") and blocked.get("strategy") != data.get("strategy"):
            continue
        target_slices = blocked.get("target_slice_ids") or []
        if target_slices and target_slices != (data.get("target_slice_ids") or []):
            continue
        return blocked.get("reason") or "blocked"
    return ""
