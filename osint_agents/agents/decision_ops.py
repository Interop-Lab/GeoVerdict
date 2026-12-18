"""Convert subject-agent commit decisions into GraphEditOps."""

from __future__ import annotations

from typing import Any, Dict, List, Optional

from osint_agents.graph.edits import (
    AcceptAmbiguity,
    AcceptDepthShortfall,
    DeactivateDominance,
    DeactivateRefute,
    DeactivateSupport,
    GraphEditOp,
    MarkIncomparable,
    RetireHypothesis,
)


def decision_ops_from_action(action: Any, snapshot: Any) -> List[GraphEditOp]:
    data = action.to_dict() if hasattr(action, "to_dict") else dict(action or {})
    if data.get("batch_decisions"):
        ops = []
        for sub in data["batch_decisions"]:
            ops.extend(decision_ops_from_action(sub, snapshot))
        return ops

    issue = _find_issue(snapshot, data.get("issue_key"))
    issue_type = str(data.get("issue_type") or issue.get("issue_type") or issue.get("kind") or "").upper()
    decision_op = str(data.get("decision_op") or "").strip()
    rationale = str(data.get("rationale") or data.get("strategy") or "agent commit decision")
    semantic_audit_remove = (
        str(data.get("work_mode") or "").strip().lower() == "semantic_audit"
        and str(data.get("audit_verdict") or "").strip().lower() == "remove"
    )

    if not decision_op:
        if issue_type in ("PEER_TIE", "PEER_TIE".lower(), "peer_tie"):
            decision_op = "accept_ambiguity"
        elif issue_type in ("RESOLUTION", "resolution"):
            decision_op = "accept_depth_shortfall"
        else:
            decision_op = "mark_incomparable"

    if decision_op == "accept_ambiguity":
        peer_key = data.get("peer_key") or issue.get("peer_key") or data.get("issue_key") or "unknown_peer"
        alternatives = data.get("alternatives") or issue.get("hyp_ids") or data.get("target_hyp_ids") or []
        return [
            AcceptAmbiguity(
                peer_key=str(peer_key),
                alternatives=[str(x) for x in alternatives if x],
                reason=rationale,
            )
        ]

    if decision_op == "accept_depth_shortfall":
        hyp_id = data.get("parent_hyp_id") or issue.get("hyp_id")
        if not hyp_id:
            targets = data.get("target_hyp_ids") or []
            hyp_id = targets[0] if targets else None
        if not hyp_id:
            return []
        return [
            AcceptDepthShortfall(
                hyp_id=str(hyp_id),
                actual_depth=int(issue.get("actual_depth") or data.get("actual_depth") or 0),
                target_depth=int(issue.get("target_depth") or data.get("target_depth") or 0),
                reason=rationale,
            )
        ]

    if decision_op == "mark_incomparable":
        pair = _first_pair(data, issue)
        if not pair:
            return []
        return [
            MarkIncomparable(
                source_id=str(pair[0]),
                target_id=str(pair[1]),
                reason=rationale,
            )
        ]

    if decision_op == "deactivate_support":
        edge = data.get("target_edge") or {}
        src = edge.get("source_id")
        tgt = edge.get("target_id")
        if not src or not tgt:
            return []
        return [
            DeactivateSupport(
                observation_id=str(src),
                hyp_id=str(tgt),
                reason=rationale,
                block_rebuild=semantic_audit_remove,
                deactivated_by="semantic_audit" if semantic_audit_remove else "",
            )
        ]

    if decision_op == "deactivate_refute":
        edge = data.get("target_edge") or {}
        src = edge.get("source_id")
        tgt = edge.get("target_id")
        if not src or not tgt:
            return []
        return [
            DeactivateRefute(
                observation_id=str(src),
                hyp_id=str(tgt),
                reason=rationale,
                block_rebuild=semantic_audit_remove,
                deactivated_by="semantic_audit" if semantic_audit_remove else "",
            )
        ]

    if decision_op == "deactivate_dominance":
        edge = data.get("target_edge") or {}
        src = edge.get("source_id")
        tgt = edge.get("target_id")
        if not src or not tgt:
            return []
        dom_type = edge.get("dominance_type")
        induced = edge.get("induced_by_obs")
        return [
            DeactivateDominance(
                source_id=str(src),
                target_id=str(tgt),
                reason=rationale,
                block_rebuild=semantic_audit_remove,
                deactivated_by="semantic_audit" if semantic_audit_remove else "",
                dominance_type=str(dom_type) if dom_type else None,
                induced_by_obs=str(induced) if induced else None,
            )
        ]

    if decision_op == "retire_hypothesis":
        hyp_id = data.get("target_node_id") or data.get("parent_hyp_id") or issue.get("hyp_id")
        if not hyp_id:
            targets = data.get("target_hyp_ids") or []
            hyp_id = targets[0] if targets else None
        if not hyp_id:
            return []
        return [
            RetireHypothesis(
                hyp_id=str(hyp_id),
                reason=rationale,
            )
        ]

    return []


def _issues(snapshot: Any) -> List[Dict[str, Any]]:
    return list(getattr(snapshot, "open_issues", None) or getattr(snapshot, "open_conflicts", []) or [])


def _find_issue(snapshot: Any, issue_key: Optional[str]) -> Dict[str, Any]:
    if not issue_key:
        return {}
    for issue in _issues(snapshot):
        if isinstance(issue, dict) and issue.get("key") == issue_key:
            return issue
    return {}


def _first_pair(data: Dict[str, Any], issue: Dict[str, Any]) -> Optional[List[str]]:
    pairs = data.get("criticize_pairs") or []
    if pairs and isinstance(pairs[0], (list, tuple)) and len(pairs[0]) >= 2:
        return [str(pairs[0][0]), str(pairs[0][1])]
    refute_id = issue.get("refute_obs_id") or issue.get("refute_id")
    support_ids = issue.get("support_obs_ids") or issue.get("compare_support_ids") or []
    if refute_id and support_ids:
        return [str(support_ids[0]), str(refute_id)]
    return None
