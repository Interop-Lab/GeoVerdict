"""
Build TaskMessage payloads from the CSG, PendingAction, and GraphSnapshot.

Paper mapping:
  - Sec. 3.3 and Algorithm 1: the Supervisor dispatches bounded Scout,
    Locator, or Critic tasks selected by the deterministic planner.

This module formats those dispatches for workers. It does not analyze the graph
or apply graph edits.
"""

from __future__ import annotations

from typing import Any, Dict, List, Literal, Optional, Tuple, Union

from osint_agents.graph.csg import CognitiveStateGraph
from osint_agents.graph.engine import GraphSnapshot
from osint_agents.graph.planner import PendingAction
from osint_agents.graph.messages import TaskMessage
from osint_agents.graph.adapters import (
    slice_contexts,
    hypo_contexts,
    conflict_contexts_from_snapshot,
)


def segment_slice_id(segment: Dict[str, Any]) -> Optional[str]:
    """Vision/SAM segment primary key (id or segment_id)."""
    sid = segment.get("id") or segment.get("segment_id")
    if sid is None:
        return None
    return str(sid)


def geo_worker_mode_from_pending(
    pending: Optional[Union[PendingAction, Dict[str, Any]]],
) -> Literal["bootstrap", "synthesis"]:
    """Return synthesis for refine actions; otherwise return bootstrap."""
    p = _pending_dict(pending)  # type: ignore[arg-type]
    return "synthesis" if (p.get("mode") or "initial") == "refine" else "bootstrap"


def select_segments_for_slice_task(
    segments: List[Dict[str, Any]],
    *,
    tag: str,
    task: Optional[Dict[str, Any]],
    pending: Optional[Union[PendingAction, Dict[str, Any]]],
    max_segments: int = 0,
) -> Tuple[List[Dict[str, Any]], str, int]:
    """Choose image segments for a slice worker from planner targets."""
    all_segments = list(segments or [])
    if max_segments > 0:
        all_segments = all_segments[:max_segments]

    p = _pending_dict(pending)  # type: ignore[arg-type]
    planner_ids = {str(s) for s in (p.get("slice_ids") or []) if s}
    task = task or {}

    if tag != "slice_refine" and not planner_ids:
        return all_segments, "initial-full", 0

    target_ids = planner_ids or {
        s.get("slice_id")
        for s in (task.get("target_slices") or [])
        if isinstance(s, dict) and s.get("slice_id")
    }
    if not target_ids:
        return [], "refine-skip-no-targets", len(all_segments)

    selected = [s for s in all_segments if segment_slice_id(s) in target_ids]
    skipped = len(all_segments) - len(selected)
    return selected, f"refine-targeted({len(selected)})", skipped


def sync_viable_candidates_to_hypotheses(state: Dict[str, Any]) -> None:
    """Expose viable candidates as hypotheses before geo refinement."""
    candidates = state.get("all_candidates") or []
    viable = [
        c for c in candidates if isinstance(c, dict) and c.get("status") != "excluded"
    ]
    if viable:
        state["hypotheses"] = viable
        state["all_candidates"] = viable
        return
    hyps = [h for h in (state.get("hypotheses") or []) if isinstance(h, dict)]
    if hyps and not state.get("all_candidates"):
        state["all_candidates"] = hyps


def _pending_dict(pending: Optional[PendingAction]) -> Dict[str, Any]:
    if pending is None:
        return {}
    return pending.to_dict() if hasattr(pending, "to_dict") else dict(pending)


def slice_tag_from_pending(
    pending: Optional[Union[PendingAction, Dict[str, Any]]],
) -> str:
    """Return a targeted slice tag when the planner names slices."""
    p = _pending_dict(pending)  # type: ignore[arg-type]
    if p.get("slice_ids"):
        return "slice_refine"
    intent = str(p.get("intent") or "")
    if intent and intent != "explore":
        return "slice_refine"
    return "slice"


def compose_slice_message(
    *,
    csg: CognitiveStateGraph,
    snap: GraphSnapshot,
    pending: Optional[PendingAction],
    image_path: str,
    graph_round: int,
    prior_clues: Optional[List[Dict[str, Any]]] = None,
    input_mode: str = "image_slice",
) -> TaskMessage:
    """Build a Scout-style slice task from planner targets and graph context."""
    p = _pending_dict(pending)
    tag = slice_tag_from_pending(pending)
    planner_slice_ids = [str(s) for s in (p.get("slice_ids") or []) if s]
    if planner_slice_ids:
        target_slices = slice_contexts(csg, planner_slice_ids)
    elif tag == "slice_refine":
        target_slices = slice_contexts(csg, [])
    else:
        target_slices = slice_contexts(csg)

    cue_intent = p.get("intent") or ""
    missing = list(p.get("missing_cue_types") or [])
    if cue_intent and cue_intent != "explore":
        intent = (
            f"Collect {cue_intent} evidence on target slices to break peer tie "
            f"or resolve factual conflict. Focus tools: OCR, plate, visual."
        )
        exploration_goal = f"Primary cue_type target: {cue_intent}"
    elif tag == "slice_refine":
        intent = "Re-examine target slices for unresolved conflicts."
        exploration_goal = "Confirm or refute leading hypotheses."
    else:
        intent = "Explore slices: extract clues and attach Supports/Refutes."
        exploration_goal = "Infer region ranges; city pinning optional."

    action_value = p.get("action_value")
    if action_value is None and snap.action_values:
        top = snap.action_values[0]
        if isinstance(top, dict):
            action_value = top.get("value")

    return TaskMessage(
        task_id=f"{tag}_r{graph_round}",
        to="slice",
        capability="execute",
        intent=intent,
        image_path=image_path,
        round=graph_round,
        triggered_by=p.get("triggered_by", ""),
        missing_cue_types=missing,
        action_value=action_value,
        target_slices=target_slices,
        focus_hypotheses=hypo_contexts(csg),
        open_conflicts=conflict_contexts_from_snapshot(snap.open_conflicts),
        constraints={"max_tools": 3},
        input_mode=input_mode,
        prior_clues=list(prior_clues or []),
        exploration_goal=exploration_goal,
    )


def compose_geo_message(
    *,
    csg: CognitiveStateGraph,
    snap: GraphSnapshot,
    pending: Optional[PendingAction],
    image_path: str,
    graph_round: int,
) -> TaskMessage:
    """Build a Locator-style bootstrap or refinement task."""
    p = _pending_dict(pending)
    mode = p.get("mode") or "initial"
    parent_hyp_id = p.get("parent_hyp_id")
    parent_path: List[str] = []
    if parent_hyp_id and csg.has_node(str(parent_hyp_id)):
        parent_path = list(csg.node(str(parent_hyp_id)).get("geo_path") or [])

    if mode == "refine":
        intent = (
            f"Refine hypotheses under parent {parent_hyp_id} "
            f"({'>'.join(parent_path) or 'unknown'}): propose city-level children."
        )
        focus = hypo_contexts(csg, [str(parent_hyp_id)] if parent_hyp_id else None)
        if not focus:
            focus = hypo_contexts(csg)
    else:
        intent = "Generate initial coarse region hypotheses from image and CSG context."
        focus = hypo_contexts(csg)

    return TaskMessage(
        task_id=f"geo_{mode}_r{graph_round}",
        to="geo",
        capability="generate",
        mode=mode,
        parent_hyp_id=str(parent_hyp_id) if parent_hyp_id else None,
        intent=intent,
        image_path=image_path,
        round=graph_round,
        triggered_by=p.get("triggered_by", ""),
        target_slices=slice_contexts(csg),
        focus_hypotheses=focus,
        open_conflicts=conflict_contexts_from_snapshot(snap.open_conflicts),
        constraints={"max_tools": 0},
    )


def compose_critic_message(
    *,
    csg: CognitiveStateGraph,
    snap: GraphSnapshot,
    pending: Optional[PendingAction],
    graph_round: int,
) -> TaskMessage:
    """Build a Critic task for pairwise priority judgments."""
    p = _pending_dict(pending)
    pairs = list(p.get("criticize_pairs") or [])
    return TaskMessage(
        task_id=f"critic_r{graph_round}",
        to="critic",
        capability="criticize",
        intent="Pairwise domination ruling for factual conflicts.",
        round=graph_round,
        triggered_by=p.get("triggered_by", ""),
        criticize_pairs=[tuple(x) for x in pairs if isinstance(x, (list, tuple)) and len(x) >= 2],
        focus_hypotheses=hypo_contexts(csg),
        open_conflicts=conflict_contexts_from_snapshot(snap.open_conflicts),
    )


def compose_task_for_decision(
    decision_action: str,
    *,
    csg: CognitiveStateGraph,
    snap: GraphSnapshot,
    pending: Optional[PendingAction],
    image_path: str,
    graph_round: int,
    prior_clues: Optional[List[Dict[str, Any]]] = None,
    input_mode: str = "image_slice",
) -> Optional[TaskMessage]:
    """Dispatch to the payload builder matching a SupervisorDecision action."""
    from osint_agents.graph.messages import (
        ACTION_ASK_SLICE,
        ACTION_GEO_BOOTSTRAP,
        ACTION_GEO_SYNTHESIS,
        ACTION_ASK_CRITIC,
    )

    if decision_action == ACTION_ASK_SLICE:
        return compose_slice_message(
            csg=csg,
            snap=snap,
            pending=pending,
            image_path=image_path,
            graph_round=graph_round,
            prior_clues=prior_clues,
            input_mode=input_mode,
        )
    if decision_action in (ACTION_GEO_BOOTSTRAP, ACTION_GEO_SYNTHESIS):
        return compose_geo_message(
            csg=csg,
            snap=snap,
            pending=pending,
            image_path=image_path,
            graph_round=graph_round,
        )
    if decision_action == ACTION_ASK_CRITIC:
        return compose_critic_message(
            csg=csg,
            snap=snap,
            pending=pending,
            graph_round=graph_round,
        )
    return None
