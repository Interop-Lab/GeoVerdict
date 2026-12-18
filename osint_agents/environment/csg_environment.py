"""
Deterministic environment boundary for CSG observation and graph edits.

The agent observes state, requests worker actions, and commits GraphEditOps;
only the environment owns validation and application of writes to the CSG.

Paper mapping:
  - Sec. 3.3 and Algorithm 1: workers produce findings, while validated graph
    edits realize the transition G_{t+1} = Phi(G_t, a_t).
  - Centralized mutation keeps graph diagnostics deterministic and auditable.
"""

from __future__ import annotations

import logging
from copy import deepcopy
from dataclasses import dataclass, field
from typing import Any, Callable, Dict, List, Optional

from osint_agents.graph.csg import CognitiveStateGraph
from osint_agents.graph.csg import DominanceType, NodeType
from osint_agents.graph.edits import GraphEditOp
from osint_agents.graph.engine import GraphSnapshot
from osint_agents.steward.steward import CSGSteward

logger = logging.getLogger(__name__)


@dataclass
class OpsValidationResult:
    """Structural validation result for a proposed graph-edit batch."""

    ok: bool
    errors: List[str] = field(default_factory=list)
    warnings: List[str] = field(default_factory=list)


@dataclass
class GraphDelta:
    """Effective graph change after an Agent/Worker commit."""

    before_stats: Dict[str, Any] = field(default_factory=dict)
    after_stats: Dict[str, Any] = field(default_factory=dict)
    added_nodes: int = 0
    added_edges: int = 0
    graph_metadata_changed: bool = False
    open_issues_before: int = 0
    open_issues_after: int = 0
    changed_top: bool = False
    changed_ranking: bool = False
    effective_progress: bool = False
    reason: str = ""

    def to_dict(self) -> Dict[str, Any]:
        return {
            "before_stats": self.before_stats,
            "after_stats": self.after_stats,
            "added_nodes": self.added_nodes,
            "added_edges": self.added_edges,
            "graph_metadata_changed": self.graph_metadata_changed,
            "open_issues_before": self.open_issues_before,
            "open_issues_after": self.open_issues_after,
            "changed_top": self.changed_top,
            "changed_ranking": self.changed_ranking,
            "effective_progress": self.effective_progress,
            "reason": self.reason,
        }


@dataclass
class EnvObservation:
    """Environment return value after observe, reset, or apply operations."""

    csg: CognitiveStateGraph
    snapshot: Optional[GraphSnapshot]
    applied_ops: int = 0
    graph_delta: GraphDelta = field(default_factory=GraphDelta)
    validation: OpsValidationResult = field(
        default_factory=lambda: OpsValidationResult(ok=True)
    )
    info: Dict[str, Any] = field(default_factory=dict)


class CSGEnvironment:
    """Own CSG lifecycle, observation, validation, and edit commits."""

    def __init__(
        self,
        csg: Optional[CognitiveStateGraph] = None,
        *,
        on_csg_update: Optional[Callable[[CognitiveStateGraph, str], None]] = None,
    ) -> None:
        self.csg = csg or CognitiveStateGraph()
        self.steward = CSGSteward(self.csg)
        self.steward.on_csg_update = on_csg_update

    @property
    def coord(self):
        return self.steward.coord

    @property
    def edit_log(self) -> List[Dict[str, Any]]:
        return self.steward.edit_log

    def reset(
        self,
        *,
        csg: Optional[CognitiveStateGraph] = None,
        on_csg_update: Optional[Callable[[CognitiveStateGraph, str], None]] = None,
    ) -> EnvObservation:
        """Replace the current graph and return the initial environment state."""
        self.csg = csg or CognitiveStateGraph()
        self.steward = CSGSteward(self.csg)
        self.steward.on_csg_update = on_csg_update
        return EnvObservation(csg=self.csg, snapshot=None, info={"event": "reset"})

    def observe(self) -> GraphSnapshot:
        """Return a deterministic snapshot of the current graph."""
        return self.steward.coord.analyze_round()

    def validate_ops(
        self,
        ops: List[GraphEditOp],
        snapshot: Optional[GraphSnapshot] = None,
    ) -> OpsValidationResult:
        """Validate proposed edits against current and batch-created node types."""
        errors: List[str] = []
        warnings: List[str] = []
        known_types: Dict[str, str] = {
            nid: data.get("ntype")
            for nid, data in self.csg.g.nodes(data=True)
            if data.get("ntype")
        }
        for op in ops or []:
            kind = getattr(op, "kind", None)
            if kind == "add_slice":
                known_types[str(getattr(op, "slice_id", ""))] = NodeType.SLICE
            elif kind == "add_observation":
                known_types[str(getattr(op, "observation_id", ""))] = NodeType.OBSERVATION
            elif kind == "add_hypothesis":
                known_types[str(getattr(op, "hyp_id", ""))] = NodeType.HYPOTHESIS
        for idx, op in enumerate(ops or []):
            kind = getattr(op, "kind", None)
            if not kind:
                errors.append(f"op[{idx}] is missing kind")
            if not hasattr(op, "apply"):
                errors.append(f"op[{idx}] kind={kind!r} is not applicable")
                continue
            if kind == "supports":
                obs_id = getattr(op, "observation_id", "")
                hyp_id = getattr(op, "hyp_id", "")
                self._require_node_type(errors, idx, obs_id, NodeType.OBSERVATION, known_types)
                self._require_node_type(errors, idx, hyp_id, NodeType.HYPOTHESIS, known_types)
            elif kind == "refutes":
                obs_id = getattr(op, "observation_id", "")
                hyp_id = getattr(op, "hyp_id", "")
                self._require_node_type(errors, idx, obs_id, NodeType.OBSERVATION, known_types)
                self._require_node_type(errors, idx, hyp_id, NodeType.HYPOTHESIS, known_types)
            elif kind == "dominates":
                src = getattr(op, "winner_id", "")
                dst = getattr(op, "loser_id", "")
                dom_type = getattr(op, "dominance_type", DominanceType.OBS)
                if dom_type == DominanceType.HYP:
                    self._require_node_type(errors, idx, src, NodeType.HYPOTHESIS, known_types)
                    self._require_node_type(errors, idx, dst, NodeType.HYPOTHESIS, known_types)
                    induced = getattr(op, "induced_by_obs", None)
                    self._require_node_type(errors, idx, induced, NodeType.OBSERVATION, known_types)
                else:
                    self._require_node_type(errors, idx, src, NodeType.OBSERVATION, known_types)
                    self._require_node_type(errors, idx, dst, NodeType.OBSERVATION, known_types)
            elif kind == "hyp_dominates":
                self._require_node_type(
                    errors, idx, getattr(op, "observation_id", None), NodeType.OBSERVATION, known_types
                )
                self._require_node_type(
                    errors, idx, getattr(op, "stronger_hyp_id", None), NodeType.HYPOTHESIS, known_types
                )
                self._require_node_type(
                    errors, idx, getattr(op, "weaker_hyp_id", None), NodeType.HYPOTHESIS, known_types
                )
            elif kind == "mark_incomparable":
                relation_type = getattr(op, "relation_type", DominanceType.OBS) or DominanceType.OBS
                expected_type = (
                    NodeType.HYPOTHESIS
                    if relation_type == DominanceType.HYP
                    else NodeType.OBSERVATION
                )
                self._require_node_type(
                    errors, idx, getattr(op, "source_id", None) or getattr(op, "node_a", None), expected_type, known_types
                )
                self._require_node_type(
                    errors, idx, getattr(op, "target_id", None) or getattr(op, "node_b", None), expected_type, known_types
                )
            elif kind == "accept_depth_shortfall":
                self._require_node_type(
                    errors, idx, getattr(op, "hyp_id", None), NodeType.HYPOTHESIS, known_types
                )
            elif kind in {"deactivate_support", "deactivate_refute"}:
                self._require_node_type(
                    errors, idx, getattr(op, "observation_id", None), NodeType.OBSERVATION, known_types
                )
                self._require_node_type(
                    errors, idx, getattr(op, "hyp_id", None), NodeType.HYPOTHESIS, known_types
                )
            elif kind == "retire_hypothesis":
                self._require_node_type(
                    errors, idx, getattr(op, "hyp_id", None), NodeType.HYPOTHESIS, known_types
                )
        return OpsValidationResult(ok=not errors, errors=errors, warnings=warnings)

    def _require_node_type(
        self,
        errors: List[str],
        op_idx: int,
        node_id: Any,
        expected: str,
        known_types: Dict[str, str],
    ) -> None:
        """Append a validation error unless node_id has the expected CSG type."""
        if not node_id:
            errors.append(f"op[{op_idx}] missing {expected} node id")
            return
        actual = known_types.get(str(node_id))
        if actual is None:
            errors.append(f"op[{op_idx}] references missing node {node_id!r}")
            return
        if actual != expected:
            errors.append(
                f"op[{op_idx}] node {node_id!r} has type {actual!r}, expected {expected!r}"
            )

    def apply_ops(
        self,
        ops: List[GraphEditOp],
        *,
        origin: str,
        snapshot: Optional[GraphSnapshot] = None,
    ) -> EnvObservation:
        """Validate and commit graph edits through the steward facade."""
        before_snapshot = snapshot or self.observe()
        before_stats = self.csg.stats()
        before_nodes = set(self.csg.g.nodes())
        before_edges = {
            (u, v, key)
            for u, v, key, _ in self.csg.iter_edges(keys=True, data=True)
        }
        before_graph_attrs = deepcopy(dict(self.csg.g.graph))
        validation = self.validate_ops(ops, snapshot)
        if not validation.ok:
            logger.warning("[CSGEnvironment] rejected ops from %s: %s", origin, validation.errors)
            return EnvObservation(
                csg=self.csg,
                snapshot=snapshot,
                applied_ops=0,
                graph_delta=GraphDelta(before_stats=before_stats, after_stats=before_stats, reason="validation_failed"),
                validation=validation,
                info={"origin": origin},
            )
        applied = self.steward.apply_ops(ops, origin=origin)
        after_snapshot = self.observe()
        after_stats = self.csg.stats()
        delta = self._graph_delta(
            before_snapshot=before_snapshot,
            after_snapshot=after_snapshot,
            before_stats=before_stats,
            after_stats=after_stats,
            before_nodes=before_nodes,
            before_edges=before_edges,
            before_graph_attrs=before_graph_attrs,
        )
        return EnvObservation(
            csg=self.csg,
            snapshot=after_snapshot,
            applied_ops=applied,
            graph_delta=delta,
            validation=validation,
            info={"origin": origin},
        )

    def _graph_delta(
        self,
        *,
        before_snapshot: GraphSnapshot,
        after_snapshot: GraphSnapshot,
        before_stats: Dict[str, Any],
        after_stats: Dict[str, Any],
        before_nodes: set,
        before_edges: set,
        before_graph_attrs: Dict[str, Any],
    ) -> GraphDelta:
        """Summarize whether a committed batch changed the active graph state."""
        new_node_ids = set(self.csg.g.nodes()) - before_nodes
        added_nodes = len(new_node_ids)
        after_edges = {
            (u, v, key)
            for u, v, key, _ in self.csg.iter_edges(keys=True, data=True)
        }
        added_edges = len(after_edges - before_edges)
        graph_metadata_changed = dict(self.csg.g.graph) != before_graph_attrs
        before_issues = getattr(before_snapshot, "open_issues", None) or before_snapshot.open_conflicts or []
        after_issues = getattr(after_snapshot, "open_issues", None) or after_snapshot.open_conflicts or []
        changed_top = before_snapshot.top() != after_snapshot.top()
        changed_ranking = list(before_snapshot.ranking or []) != list(after_snapshot.ranking or [])
        issue_count_dropped = len(after_issues) < len(before_issues)
        new_node_types = {
            str(self.csg.node(nid).get("ntype") or "")
            for nid in new_node_ids
            if self.csg.has_node(nid)
        }
        obs_only_node_addition = bool(new_node_types) and new_node_types <= {NodeType.OBSERVATION}
        effective = bool(
            added_edges
            or graph_metadata_changed
            or issue_count_dropped
            or changed_top
            or changed_ranking
            or (added_nodes and not obs_only_node_addition)
        )
        reasons = []
        if added_nodes:
            reasons.append(f"added_nodes={added_nodes}")
        if added_edges:
            reasons.append(f"added_edges={added_edges}")
        if obs_only_node_addition and not (
            added_edges or graph_metadata_changed or issue_count_dropped or changed_top or changed_ranking
        ):
            reasons.append("obs_only_nodes_unattached")
        if graph_metadata_changed:
            reasons.append("graph_metadata_changed")
        if issue_count_dropped:
            reasons.append("open_issues_decreased")
        if changed_top:
            reasons.append("top_changed")
        if changed_ranking:
            reasons.append("ranking_changed")
        return GraphDelta(
            before_stats=before_stats,
            after_stats=after_stats,
            added_nodes=added_nodes,
            added_edges=added_edges,
            graph_metadata_changed=graph_metadata_changed,
            open_issues_before=len(before_issues),
            open_issues_after=len(after_issues),
            changed_top=changed_top,
            changed_ranking=changed_ranking,
            effective_progress=effective,
            reason=", ".join(reasons) if reasons else "no_effective_graph_change",
        )

    def apply_worker_ops(self, state: Dict[str, Any], *, worker: str, origin: str) -> EnvObservation:
        """Project worker state into GraphEditOps and commit them."""
        from osint_agents.steward.ops_builders import ops_from_worker_state

        ops = ops_from_worker_state(state, worker=worker)
        return self.apply_ops(ops, origin=origin)

    def check_convergence(self) -> Dict[str, Any]:
        """Return the current deterministic convergence summary."""
        snap = self.observe()
        return {
            "should_stop": snap.should_stop,
            "stop_reason": snap.stop_reason,
            "top_hypothesis_id": snap.top(),
            "open_issues_count": len(getattr(snap, "open_issues", snap.open_conflicts)),
        }
