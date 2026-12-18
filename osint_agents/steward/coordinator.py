"""
CSG steward coordinator: analyze, plan, and decide.

Paper mapping:
  - Sec. 3.3 and Algorithm 1: recompute the graph snapshot, select a legal
    pending action, and convert it into a SupervisorDecision.

The coordinator owns the issue registry and PendingAction lifecycle, while CSG
mutation remains behind the steward/environment apply_ops path.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, Optional

from osint_agents.graph.csg import CognitiveStateGraph
from osint_agents.graph.engine import GraphSnapshot, analyze
from osint_agents.graph.planner import (
    PendingAction,
    plan,
    bump_conflict_registry,
)
from osint_agents.graph.messages import (
    SupervisorDecision,
    ACTION_GEO_BOOTSTRAP,
    ACTION_ASK_SLICE,
    ACTION_GEO_SYNTHESIS,
    ACTION_ASK_CRITIC,
    ACTION_FINALIZE,
)


def must_criticize(snap: GraphSnapshot, pending: Optional[PendingAction]) -> bool:
    """Return True when a factual Conflict must be routed to the Critic."""
    if pending and pending.capability == "criticize" and pending.criticize_pairs:
        return True
    factual = [c for c in snap.open_conflicts if c.get("kind") == "factual"]
    if not factual:
        return False
    for c in factual:
        if c.get("compare_support_ids"):
            return True
    return False


@dataclass
class Coordinator:
    """Coordinate deterministic analysis, planning, and supervisor decisions."""

    csg: CognitiveStateGraph
    pending_action: Optional[PendingAction] = None
    conflict_registry: Dict[str, int] = field(default_factory=dict)
    last_snapshot: Optional[GraphSnapshot] = None

    def analyze_round(self) -> GraphSnapshot:
        """Analyze the current CSG and cache the snapshot for this round."""
        snap = analyze(self.csg, self.conflict_registry)
        self.last_snapshot = snap
        return snap

    def plan_round(self, snap: Optional[GraphSnapshot] = None) -> Optional[PendingAction]:
        """Select and cache the next PendingAction from a snapshot."""
        snap = snap or self.last_snapshot
        if snap is None:
            snap = self.analyze_round()
        self.pending_action = plan(self.csg, snap, self.conflict_registry)
        return self.pending_action

    def record_dispatch(self) -> None:
        """Call after a pending action has been dispatched to workers."""
        if self.pending_action:
            bump_conflict_registry(self.conflict_registry, self.pending_action)
            self.pending_action = None

    def pending_to_decision(
        self,
        action: PendingAction,
        *,
        stop: bool = False,
    ) -> SupervisorDecision:
        """Map a PendingAction capability to a SupervisorDecision."""
        cap = action.capability
        rationale = f"[planner] {action.triggered_by or cap}"
        if cap == "finalize":
            return SupervisorDecision(
                action=ACTION_FINALIZE,
                rationale=rationale or "engine/planner finalize",
                stop=True,
            )
        if cap == "criticize":
            hyp_ids = []
            if self.last_snapshot:
                for c in self.last_snapshot.open_conflicts:
                    if c.get("kind") == "factual" and c.get("hyp_id"):
                        hyp_ids.append(c["hyp_id"])
            return SupervisorDecision(
                action=ACTION_ASK_CRITIC,
                rationale=rationale,
                target_hyp_ids=sorted(set(hyp_ids)),
            )
        if cap == "execute":
            return SupervisorDecision(
                action=ACTION_ASK_SLICE,
                rationale=rationale + (f" intent={action.intent}" if action.intent else ""),
                target_slice_ids=list(action.slice_ids),
            )
        if cap == "generate":
            if action.mode == "refine":
                return SupervisorDecision(
                    action=ACTION_GEO_SYNTHESIS,
                    rationale=rationale + f" refine parent={action.parent_hyp_id}",
                    target_hyp_ids=[action.parent_hyp_id] if action.parent_hyp_id else [],
                )
            return SupervisorDecision(
                action=ACTION_GEO_BOOTSTRAP,
                rationale=rationale + f" mode={action.mode or 'initial'}",
            )
        return SupervisorDecision(action=ACTION_FINALIZE, rationale=rationale, stop=stop)

    def decision_from_plan_or_stop(self, snap: GraphSnapshot) -> SupervisorDecision:
        """Produce the next routing decision or finalize on convergence."""
        if snap.should_stop:
            return SupervisorDecision(
                action=ACTION_FINALIZE,
                rationale=snap.stop_reason or "engine convergence",
                stop=True,
            )
        if self.pending_action is None:
            self.plan_round(snap)
        if self.pending_action is None:
            return SupervisorDecision(
                action=ACTION_FINALIZE,
                rationale="no pending action",
                stop=True,
            )
        if self.pending_action.capability == "finalize":
            return self.pending_to_decision(self.pending_action, stop=True)
        return self.pending_to_decision(self.pending_action)
