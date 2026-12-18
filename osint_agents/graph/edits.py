"""
Typed, idempotent graph edits for the Cognitive State Graph.

Observation nodes carry both tool output and geographic semantics. Stable
observation IDs ensure idempotent writes.

Paper mapping:
  - Sec. 3.2: edits create typed nodes and relations in the CSG.
  - Sec. 3.3 and Algorithm 1: ``apply_ops`` realizes the update
    G_{t+1} = Phi(G_t, a_t).
  - Each edit is local, so a later audit or Critic decision can deactivate one
    assertion without rewriting the rest of the trajectory.

The validation pass simulates the batch before mutating the live graph. This
keeps malformed worker results from creating partial graph updates.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field, asdict
from typing import Any, Dict, List, Optional, Set, Tuple, Union

from osint_agents.graph.csg import (
    CognitiveStateGraph,
    DominanceType,
    NodeType,
    EdgeType,
    WEAKENED,
    normalize_hypothesis_status,
)
from osint_agents.graph.observation_schema import normalize_observation_payload

_logger = logging.getLogger(__name__)


@dataclass
class AddSlice:
    """Create or update a Slice node used for local visual evidence."""

    slice_id: str
    bbox: List[int] = field(default_factory=list)
    save_path: str = ""
    keyword: str = ""
    applied_tools: List[str] = field(default_factory=list)
    enhanced_path: Optional[str] = None
    kind: str = "add_slice"

    def apply(self, csg: CognitiveStateGraph) -> None:
        if csg.has_node(self.slice_id):
            csg.update_node(
                self.slice_id,
                bbox=self.bbox or None,
                save_path=self.save_path or None,
                keyword=self.keyword or None,
                applied_tools=self.applied_tools or None,
                enhanced_path=self.enhanced_path,
            )
            return
        csg.add_slice(
            node_id=self.slice_id,
            bbox=self.bbox,
            save_path=self.save_path,
            keyword=self.keyword,
            applied_tools=self.applied_tools,
            enhanced_path=self.enhanced_path,
        )


@dataclass
class AddHypothesis:
    """Create or update a hierarchical candidate-location hypothesis."""

    hyp_id: str
    geo_path: List[str] = field(default_factory=list)
    description: str = ""
    status: str = WEAKENED
    created_round: int = 0
    parent_hyp_id: Optional[str] = None
    phase: Optional[str] = None
    is_rival: bool = False
    confidence: Optional[float] = None
    kind: str = "add_hypothesis"

    def apply(self, csg: CognitiveStateGraph) -> None:
        if csg.has_node(self.hyp_id):
            csg.update_node(
                self.hyp_id,
                geo_path=self.geo_path or None,
                description=self.description or None,
                phase=self.phase,
                confidence=self.confidence,
                status=normalize_hypothesis_status(self.status),
                asserted_status=normalize_hypothesis_status(self.status),
            )
            csg.set_hypothesis_parent(
                self.hyp_id,
                self.parent_hyp_id,
                reasoning="hypothesis refinement",
            )
            return
        csg.add_hypothesis(
            node_id=self.hyp_id,
            geo_path=self.geo_path,
            description=self.description,
            status=normalize_hypothesis_status(self.status),
            created_round=self.created_round,
            parent_hyp_id=None,
            phase=self.phase,
            is_rival=self.is_rival,
            confidence=self.confidence,
            asserted_status=normalize_hypothesis_status(self.status),
        )
        csg.set_hypothesis_parent(
            self.hyp_id,
            self.parent_hyp_id,
            reasoning="hypothesis refinement",
        )


@dataclass
class AddObservation:
    """Create or update one canonical atomic geographic observation."""

    observation_id: str
    content: Dict[str, Any] = field(default_factory=dict)
    confidence_level: str = "MEDIUM"
    tool_name: str = ""
    source_slice_id: Optional[str] = None
    semantics: str = ""
    cue_type: str = "other"
    geographic_scope: str = ""
    reasoning: str = ""
    obs_layer: str = "raw_visual"
    obs_stage: str = "slice"
    kind: str = "add_observation"

    def apply(self, csg: CognitiveStateGraph) -> None:
        """Normalize the payload before creating or updating the node."""
        normalized = normalize_observation_payload(
            observation_id=self.observation_id,
            content=self.content,
            confidence_level=self.confidence_level,
            tool_name=self.tool_name,
            source_slice_id=self.source_slice_id,
            semantics=self.semantics,
            cue_type=self.cue_type,
            geographic_scope=self.geographic_scope,
            reasoning=self.reasoning,
            obs_layer=self.obs_layer,
            obs_stage=self.obs_stage,
        )
        if csg.has_node(self.observation_id):
            csg.update_node(
                self.observation_id,
                content=normalized["content"] or None,
                confidence_level=normalized["confidence_level"] or None,
                tool_name=normalized["tool_name"] or None,
                source_slice_id=normalized["source_slice_id"] or None,
                semantics=normalized["semantics"] or None,
                cue_type=normalized["cue_type"] or None,
                geographic_scope=normalized["geographic_scope"] or None,
                reasoning=normalized["reasoning"] or None,
                obs_layer=normalized["obs_layer"] or None,
                obs_stage=normalized["obs_stage"] or None,
            )
            return
        csg.add_observation(
            node_id=self.observation_id,
            content=normalized["content"],
            confidence_level=normalized["confidence_level"],
            tool_name=normalized["tool_name"],
            source_slice_id=normalized["source_slice_id"],
            semantics=normalized["semantics"],
            cue_type=normalized["cue_type"],
            geographic_scope=normalized["geographic_scope"],
            reasoning=normalized["reasoning"],
            obs_layer=normalized["obs_layer"],
            obs_stage=normalized["obs_stage"],
        )


@dataclass
class LinkSupports:
    """Assert that an observation supports a hypothesis."""

    observation_id: str
    hyp_id: str
    reasoning: str = ""
    kind: str = "supports"

    def apply(self, csg: CognitiveStateGraph) -> None:
        if csg.has_node(self.observation_id) and csg.has_node(self.hyp_id):
            csg.supports(self.observation_id, self.hyp_id, reasoning=self.reasoning)


@dataclass
class LinkRefutes:
    """Assert that an observation refutes a hypothesis."""

    observation_id: str
    hyp_id: str
    reasoning: str = ""
    kind: str = "refutes"

    def apply(self, csg: CognitiveStateGraph) -> None:
        if csg.has_node(self.observation_id) and csg.has_node(self.hyp_id):
            csg.refutes(self.observation_id, self.hyp_id, reasoning=self.reasoning)


@dataclass
class LinkDominates:
    """Critic verdict: winner_id strictly dominates loser_id.

    Defaults to observation reliability dominance for backward compatibility.
    """

    winner_id: str
    loser_id: str
    reasoning: str = ""
    round: int = 0
    dominance_type: str = DominanceType.OBS
    induced_by_obs: Optional[str] = None
    kind: str = "dominates"

    def apply(self, csg: CognitiveStateGraph) -> None:
        if csg.has_node(self.winner_id) and csg.has_node(self.loser_id):
            csg.dominates(
                self.winner_id,
                self.loser_id,
                reasoning=self.reasoning,
                round=self.round,
                dominance_type=self.dominance_type,
                induced_by_obs=self.induced_by_obs,
            )


@dataclass
class LinkHypDominates:
    """Record observation-induced local ordering between hypotheses."""

    observation_id: str
    stronger_hyp_id: str
    weaker_hyp_id: str
    reasoning: str = ""
    round: int = 0
    kind: str = "hyp_dominates"

    def apply(self, csg: CognitiveStateGraph) -> None:
        if (
            csg.has_node(self.observation_id)
            and csg.has_node(self.stronger_hyp_id)
            and csg.has_node(self.weaker_hyp_id)
        ):
            csg.hyp_dominates(
                self.stronger_hyp_id,
                self.weaker_hyp_id,
                induced_by_obs=self.observation_id,
                reasoning=self.reasoning,
                round=self.round,
            )


@dataclass
class DeactivateDominance:
    """Tombstone a selected Dominates relation without deleting its trace."""

    source_id: str
    target_id: str
    reason: str = ""
    block_rebuild: bool = False
    deactivated_by: str = ""
    dominance_type: Optional[str] = None
    induced_by_obs: Optional[str] = None
    kind: str = "deactivate_dominance"

    def apply(self, csg: CognitiveStateGraph) -> None:
        csg.deactivate_dominance(
            self.source_id,
            self.target_id,
            reason=self.reason,
            block_rebuild=self.block_rebuild,
            deactivated_by=self.deactivated_by,
            dominance_type=self.dominance_type,
            induced_by_obs=self.induced_by_obs,
        )


@dataclass
class DeactivateSupport:
    """Tombstone a selected Supports relation."""

    observation_id: str
    hyp_id: str
    reason: str = ""
    block_rebuild: bool = False
    deactivated_by: str = ""
    kind: str = "deactivate_support"

    def apply(self, csg: CognitiveStateGraph) -> None:
        csg.deactivate_evidence_edge(
            self.observation_id,
            self.hyp_id,
            EdgeType.SUPPORTS,
            reason=self.reason,
            block_rebuild=self.block_rebuild,
            deactivated_by=self.deactivated_by,
        )


@dataclass
class DeactivateRefute:
    """Tombstone a selected Refutes relation."""

    observation_id: str
    hyp_id: str
    reason: str = ""
    block_rebuild: bool = False
    deactivated_by: str = ""
    kind: str = "deactivate_refute"

    def apply(self, csg: CognitiveStateGraph) -> None:
        csg.deactivate_evidence_edge(
            self.observation_id,
            self.hyp_id,
            EdgeType.REFUTES,
            reason=self.reason,
            block_rebuild=self.block_rebuild,
            deactivated_by=self.deactivated_by,
        )


@dataclass
class SetHypothesisStatus:
    """Store an explicit status assertion and its reason."""

    hyp_id: str
    status: str
    reason: str = ""
    kind: str = "set_hyp_status"

    def apply(self, csg: CognitiveStateGraph) -> None:
        csg.update_node(
            self.hyp_id,
            status=normalize_hypothesis_status(self.status),
            asserted_status=normalize_hypothesis_status(self.status),
            status_reason=self.reason or None,
        )


@dataclass
class RetireHypothesis:
    """Remove a hypothesis from competition while retaining its record."""

    hyp_id: str
    reason: str = ""
    kind: str = "retire_hypothesis"

    def apply(self, csg: CognitiveStateGraph) -> None:
        csg.retire_hypothesis(self.hyp_id, reason=self.reason)


@dataclass
class AcceptAmbiguity:
    """Record an accepted unresolved peer-group ambiguity."""

    peer_key: str
    alternatives: List[str] = field(default_factory=list)
    reasoning: str = ""
    reason: str = ""
    kind: str = "accept_ambiguity"

    def __post_init__(self):
        if self.reason and not self.reasoning:
            self.reasoning = self.reason
        elif self.reasoning and not self.reason:
            self.reason = self.reasoning

    def apply(self, csg: CognitiveStateGraph) -> None:
        csg.accept_ambiguity(
            self.peer_key,
            alternatives=self.alternatives,
            reasoning=self.reasoning,
            reason=self.reason,
        )


@dataclass
class AcceptDepthShortfall:
    """Record an accepted inability to reach the requested hierarchy depth."""

    hyp_id: str
    actual_depth: int
    target_depth: int
    reasoning: str = ""
    reason: str = ""
    kind: str = "accept_depth_shortfall"

    def __post_init__(self):
        if self.reason and not self.reasoning:
            self.reasoning = self.reason
        elif self.reasoning and not self.reason:
            self.reason = self.reasoning

    def apply(self, csg: CognitiveStateGraph) -> None:
        csg.accept_depth_shortfall(
            self.hyp_id,
            actual_depth=self.actual_depth,
            target_depth=self.target_depth,
            reasoning=self.reasoning,
            reason=self.reason,
        )


@dataclass
class MarkIncomparable:
    """Record that a pair was examined without asserting dominance."""

    source_id: str = ""
    target_id: str = ""
    relation_type: str = DominanceType.OBS
    reason: str = ""
    reasoning: str = ""
    node_a: str = ""
    node_b: str = ""
    kind: str = "mark_incomparable"

    def __post_init__(self):
        if self.node_a and not self.source_id:
            self.source_id = self.node_a
        elif self.source_id and not self.node_a:
            self.node_a = self.source_id
        if self.node_b and not self.target_id:
            self.target_id = self.node_b
        elif self.target_id and not self.node_b:
            self.node_b = self.target_id
        if self.reasoning and not self.reason:
            self.reason = self.reasoning
        elif self.reason and not self.reasoning:
            self.reasoning = self.reason

    def apply(self, csg: CognitiveStateGraph) -> None:
        if csg.has_node(self.source_id) and csg.has_node(self.target_id):
            csg.mark_incomparable(
                self.source_id,
                self.target_id,
                relation_type=self.relation_type,
                reason=self.reason,
            )


GraphEditOp = Union[
    AddSlice,
    AddHypothesis,
    AddObservation,
    LinkSupports,
    LinkRefutes,
    LinkDominates,
    LinkHypDominates,
    DeactivateDominance,
    DeactivateSupport,
    DeactivateRefute,
    SetHypothesisStatus,
    RetireHypothesis,
    MarkIncomparable,
    AcceptAmbiguity,
    AcceptDepthShortfall,
]


def _legacy_evidence_to_observation(op: Any) -> AddObservation:
    """Convert deprecated add_evidence ops for backward compatibility."""
    _logger.warning("Deprecated add_evidence op converted to AddObservation: %s", op)
    strength = getattr(op, "strength", "weak") or "weak"
    conf = "HIGH" if strength == "strong" else ("MEDIUM" if strength == "medium" else "LOW")
    return AddObservation(
        observation_id=getattr(op, "evidence_id", ""),
        content={"raw": getattr(op, "semantics", "")},
        confidence_level=conf,
        source_slice_id=getattr(op, "source_slice_id", None),
        semantics=getattr(op, "semantics", ""),
        cue_type=getattr(op, "evidence_type", "other"),
        geographic_scope=getattr(op, "geographic_scope", ""),
        reasoning=getattr(op, "reasoning", ""),
        obs_layer="raw_visual",
        obs_stage="legacy",
    )


def _normalize_op(op: GraphEditOp) -> GraphEditOp:
    """Convert accepted legacy shapes into the current typed edit classes."""
    kind = getattr(op, "kind", "")
    if kind == "add_evidence":
        return _legacy_evidence_to_observation(op)
    if kind == "supports" and hasattr(op, "evidence_id"):
        return LinkSupports(
            observation_id=op.evidence_id,
            hyp_id=op.hyp_id,
            reasoning=getattr(op, "reasoning", ""),
        )
    if kind == "refutes" and hasattr(op, "evidence_id"):
        return LinkRefutes(
            observation_id=op.evidence_id,
            hyp_id=op.hyp_id,
            reasoning=getattr(op, "reasoning", ""),
        )
    return op


def validate(
    csg: CognitiveStateGraph,
    ops: List[GraphEditOp],
    snapshot: Optional[Any] = None
) -> List[str]:
    """Validate a batch against a simulated CSG state before mutation.

    Paper mapping:
      - Sec. 3.2: enforce node and relation type constraints.
      - Sec. 3.3: reject malformed updates before applying
        G_{t+1} = Phi(G_t, a_t).

    Returns error strings; an empty list means that the batch is structurally
    valid. Evidence quality is intentionally outside this structural check.
    """
    errors: List[str] = []

    # Simulate only the structural fields needed to validate the batch. The
    # live graph is not mutated until every operation has passed this phase.
    simulated_nodes = {}
    for nid, attrs in csg.g.nodes(data=True):
        simulated_nodes[nid] = {
            "ntype": attrs.get("ntype"),
            "status": attrs.get("status", WEAKENED)
        }
        
    simulated_dominates: Dict[Tuple[str, str], Set[Tuple[str, Optional[str]]]] = {}
    for u, v, d in csg.iter_edges(data=True):
        if d.get("etype") == EdgeType.DOMINATES:
            actual = d.get("dominance_type") or d.get("dom_type") or d.get("type")
            if actual is None:
                actual = DominanceType.HYP if d.get("induced_by_obs") else DominanceType.OBS
            induced = d.get("induced_by_obs")
            key = (u, v)
            simulated_dominates.setdefault(key, set()).add((actual, induced))
            
    # Normalize compatibility shapes before checking operation dependencies.
    normalized = [_normalize_op(o) for o in ops]
    
    for idx, op in enumerate(normalized):
        kind = getattr(op, "kind", "")
        
        if kind == "add_slice":
            simulated_nodes[op.slice_id] = {
                "ntype": NodeType.SLICE
            }
            
        elif kind == "add_hypothesis":
            if op.hyp_id in simulated_nodes:
                existing_type = simulated_nodes[op.hyp_id]["ntype"]
                if existing_type != NodeType.HYPOTHESIS:
                    errors.append(f"Op {idx} ({op}): node '{op.hyp_id}' already exists but is of type '{existing_type}'.")
                else:
                    # Repeated node edits are idempotent but must preserve the
                    # original node type.
                    simulated_nodes[op.hyp_id]["status"] = op.status
            else:
                simulated_nodes[op.hyp_id] = {
                    "ntype": NodeType.HYPOTHESIS,
                    "status": op.status
                }
                
        elif kind == "add_observation":
            if op.source_slice_id and op.source_slice_id not in simulated_nodes:
                errors.append(f"Op {idx} ({op}): source_slice_id '{op.source_slice_id}' does not exist.")
            if op.observation_id in simulated_nodes:
                existing_type = simulated_nodes[op.observation_id]["ntype"]
                if existing_type != NodeType.OBSERVATION:
                    errors.append(f"Op {idx} ({op}): node '{op.observation_id}' already exists but is of type '{existing_type}'.")
            else:
                simulated_nodes[op.observation_id] = {
                    "ntype": NodeType.OBSERVATION
                }
                
        elif kind == "supports":
            obs_id = op.observation_id
            hyp_id = op.hyp_id
            if obs_id not in simulated_nodes:
                errors.append(f"Op {idx} ({op}): observation '{obs_id}' does not exist.")
            elif simulated_nodes[obs_id]["ntype"] != NodeType.OBSERVATION:
                errors.append(f"Op {idx} ({op}): source node '{obs_id}' is not an Observation.")
                
            if hyp_id not in simulated_nodes:
                errors.append(f"Op {idx} ({op}): hypothesis '{hyp_id}' does not exist.")
            else:
                hyp_node = simulated_nodes[hyp_id]
                if hyp_node["ntype"] != NodeType.HYPOTHESIS:
                    errors.append(f"Op {idx} ({op}): target node '{hyp_id}' is not a Hypothesis.")
                elif hyp_node["status"] == "REJECTED":
                    errors.append(f"Op {idx} ({op}): cannot link supports to REJECTED hypothesis '{hyp_id}'.")
                    
        elif kind == "refutes":
            obs_id = op.observation_id
            hyp_id = op.hyp_id
            if obs_id not in simulated_nodes:
                errors.append(f"Op {idx} ({op}): observation '{obs_id}' does not exist.")
            elif simulated_nodes[obs_id]["ntype"] != NodeType.OBSERVATION:
                errors.append(f"Op {idx} ({op}): source node '{obs_id}' is not an Observation.")
                
            if hyp_id not in simulated_nodes:
                errors.append(f"Op {idx} ({op}): hypothesis '{hyp_id}' does not exist.")
            else:
                hyp_node = simulated_nodes[hyp_id]
                if hyp_node["ntype"] != NodeType.HYPOTHESIS:
                    errors.append(f"Op {idx} ({op}): target node '{hyp_id}' is not a Hypothesis.")
                elif hyp_node["status"] == "REJECTED":
                    errors.append(f"Op {idx} ({op}): cannot link refutes to REJECTED hypothesis '{hyp_id}'.")
                    
        elif kind == "dominates":
            winner_id = op.winner_id
            loser_id = op.loser_id
            if winner_id not in simulated_nodes:
                errors.append(f"Op {idx} ({op}): winner node '{winner_id}' does not exist.")
            if loser_id not in simulated_nodes:
                errors.append(f"Op {idx} ({op}): loser node '{loser_id}' does not exist.")
                
            if winner_id in simulated_nodes and loser_id in simulated_nodes:
                w_type = simulated_nodes[winner_id]["ntype"]
                l_type = simulated_nodes[loser_id]["ntype"]
                if w_type != l_type:
                    errors.append(f"Op {idx} ({op}): Dominates must connect matching types. Winner '{winner_id}' is {w_type}, loser '{loser_id}' is {l_type}.")
                else:
                    dom_type = getattr(op, "dominance_type", DominanceType.OBS)
                    if dom_type == DominanceType.OBS and w_type != NodeType.OBSERVATION:
                        errors.append(f"Op {idx} ({op}): Dominates with type 'obs' must connect Observation nodes.")
                    elif dom_type == DominanceType.HYP and w_type != NodeType.HYPOTHESIS:
                        errors.append(f"Op {idx} ({op}): Dominates with type 'hyp' must connect Hypothesis nodes.")
                    
            simulated_dominates.setdefault((winner_id, loser_id), set()).add(
                (getattr(op, "dominance_type", DominanceType.OBS), getattr(op, "induced_by_obs", None))
            )

        elif kind == "hyp_dominates":
            obs_id = op.observation_id
            s_hyp = op.stronger_hyp_id
            w_hyp = op.weaker_hyp_id
            if obs_id not in simulated_nodes:
                errors.append(f"Op {idx} ({op}): observation '{obs_id}' does not exist.")
            elif simulated_nodes[obs_id]["ntype"] != NodeType.OBSERVATION:
                errors.append(f"Op {idx} ({op}): source node '{obs_id}' is not an Observation.")

            if s_hyp not in simulated_nodes:
                errors.append(f"Op {idx} ({op}): stronger hypothesis '{s_hyp}' does not exist.")
            elif simulated_nodes[s_hyp]["ntype"] != NodeType.HYPOTHESIS:
                errors.append(f"Op {idx} ({op}): stronger hypothesis '{s_hyp}' is not a Hypothesis.")

            if w_hyp not in simulated_nodes:
                errors.append(f"Op {idx} ({op}): weaker hypothesis '{w_hyp}' does not exist.")
            elif simulated_nodes[w_hyp]["ntype"] != NodeType.HYPOTHESIS:
                errors.append(f"Op {idx} ({op}): weaker hypothesis '{w_hyp}' is not a Hypothesis.")

            simulated_dominates.setdefault((s_hyp, w_hyp), set()).add(
                (DominanceType.HYP, obs_id)
            )

        elif kind == "deactivate_dominance":
            src = op.source_id
            tgt = op.target_id
            dom_type = getattr(op, "dominance_type", None)
            induced = getattr(op, "induced_by_obs", None)
            if src not in simulated_nodes:
                errors.append(f"Op {idx} ({op}): source node '{src}' does not exist.")
            if tgt not in simulated_nodes:
                errors.append(f"Op {idx} ({op}): target node '{tgt}' does not exist.")
            if src in simulated_nodes and tgt in simulated_nodes:
                variants = simulated_dominates.get((src, tgt))
                if dom_type is not None:
                    if variants and (dom_type, induced) in variants:
                        variants.discard((dom_type, induced))
                    else:
                        errors.append(f"Op {idx} ({op}): no matching active variant for type={dom_type} induced_by={induced} between {src} and {tgt}")
                else:
                    if variants:
                        simulated_dominates.pop((src, tgt), None)
                    else:
                        errors.append(f"Op {idx} ({op}): no matching active variant between {src} and {tgt}")

        elif kind in {"deactivate_support", "deactivate_refute"}:
            obs_id = op.observation_id
            hyp_id = op.hyp_id
            if obs_id not in simulated_nodes:
                errors.append(f"Op {idx} ({op}): observation '{obs_id}' does not exist.")
            elif simulated_nodes[obs_id]["ntype"] != NodeType.OBSERVATION:
                errors.append(f"Op {idx} ({op}): node '{obs_id}' is not an Observation.")
            if hyp_id not in simulated_nodes:
                errors.append(f"Op {idx} ({op}): hypothesis '{hyp_id}' does not exist.")
            elif simulated_nodes[hyp_id]["ntype"] != NodeType.HYPOTHESIS:
                errors.append(f"Op {idx} ({op}): node '{hyp_id}' is not a Hypothesis.")
            # Deactivation is idempotent. A stale or already inactive relation
            # is tolerated; missing nodes remain validation errors.
                    
        elif kind == "set_hyp_status":
            hyp_id = op.hyp_id
            if hyp_id not in simulated_nodes:
                errors.append(f"Op {idx} ({op}): hypothesis '{hyp_id}' does not exist.")
            elif simulated_nodes[hyp_id]["ntype"] != NodeType.HYPOTHESIS:
                errors.append(f"Op {idx} ({op}): node '{hyp_id}' is not a Hypothesis.")
            else:
                simulated_nodes[hyp_id]["status"] = op.status

        elif kind == "retire_hypothesis":
            hyp_id = op.hyp_id
            if hyp_id not in simulated_nodes:
                errors.append(f"Op {idx} ({op}): hypothesis '{hyp_id}' does not exist.")
            elif simulated_nodes[hyp_id]["ntype"] != NodeType.HYPOTHESIS:
                errors.append(f"Op {idx} ({op}): node '{hyp_id}' is not a Hypothesis.")
            else:
                simulated_nodes[hyp_id]["retired"] = True
                
        elif kind == "mark_incomparable":
            src = getattr(op, "source_id", "") or getattr(op, "node_a", "")
            tgt = getattr(op, "target_id", "") or getattr(op, "node_b", "")
            relation_type = getattr(op, "relation_type", DominanceType.OBS) or DominanceType.OBS
            expected_type = (
                NodeType.HYPOTHESIS
                if relation_type == DominanceType.HYP
                else NodeType.OBSERVATION
            )
            if src not in simulated_nodes:
                errors.append(f"Op {idx} ({op}): node '{src}' does not exist.")
            elif simulated_nodes[src]["ntype"] != expected_type:
                errors.append(
                    f"Op {idx} ({op}): node '{src}' is not a {expected_type}."
                )
            if tgt not in simulated_nodes:
                errors.append(f"Op {idx} ({op}): node '{tgt}' does not exist.")
            elif simulated_nodes[tgt]["ntype"] != expected_type:
                errors.append(
                    f"Op {idx} ({op}): node '{tgt}' is not a {expected_type}."
                )
            simulated_dominates.pop((src, tgt), None)
            simulated_dominates.pop((tgt, src), None)
            
        elif kind == "accept_ambiguity":
            for alt in op.alternatives:
                if alt not in simulated_nodes:
                    errors.append(f"Op {idx} ({op}): alternative hypothesis '{alt}' does not exist.")
                elif simulated_nodes[alt]["ntype"] != NodeType.HYPOTHESIS:
                    errors.append(f"Op {idx} ({op}): alternative node '{alt}' is not a Hypothesis.")
                    
        elif kind == "accept_depth_shortfall":
            hyp_id = op.hyp_id
            if hyp_id not in simulated_nodes:
                errors.append(f"Op {idx} ({op}): hypothesis '{hyp_id}' does not exist.")
            elif simulated_nodes[hyp_id]["ntype"] != NodeType.HYPOTHESIS:
                errors.append(f"Op {idx} ({op}): node '{hyp_id}' is not a Hypothesis.")
                
        else:
            errors.append(f"Op {idx} ({op}): unknown operation kind '{kind}'.")
            
    return errors


def apply_ops(csg: CognitiveStateGraph, ops: List[GraphEditOp], snapshot: Optional[Any] = None) -> int:
    """Validate and apply a batch of typed edits to the CSG.

    Node edits run before relation edits so every referenced endpoint exists
    when an edge operation is applied. The original operation order is
    preserved within each category.
    """
    errors = validate(csg, ops, snapshot)
    if errors:
        raise ValueError("GraphEditOps validation failed:\n" + "\n".join(errors))

    node_kinds = {"add_slice", "add_hypothesis", "add_observation", "add_evidence"}
    normalized = [_normalize_op(o) for o in ops]
    node_ops = [o for o in normalized if getattr(o, "kind", "") in node_kinds]
    edge_ops = [o for o in normalized if getattr(o, "kind", "") not in node_kinds]
    n = 0
    for op in node_ops:
        op.apply(csg)
        n += 1
    for op in edge_ops:
        op.apply(csg)
        n += 1
    return n


def ops_to_dicts(ops: List[GraphEditOp]) -> List[Dict[str, Any]]:
    """Serialize typed edits for audit logging and trajectory records."""
    return [asdict(o) for o in ops]
