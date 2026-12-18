"""
Cognitive State Graph (CSG), the structured evidence record used by GeoVerdict.

GeoVerdict inference graph contains only Slice, Observation, Hypothesis
and Supports / Refutes / Dominates edges. Provenance uses node attributes
(source_slice_id, parent_hyp_id). Conflicts and tasks are represented by
separate graph-analysis and orchestration layers.

The class is dependency-light (only networkx) so it can be unit-tested offline.

Paper mapping:
  - Sec. 3.2: node and relation semantics.
  - Sec. 3.3: graph analysis recomputes hypothesis status after every
    committed update, so an agent assertion remains revisable.

The graph stores structural assertions and provenance. Deterministic analysis
modules decide status and open issues from the current active edges.
"""

from __future__ import annotations

import itertools
import logging
from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Tuple

import networkx as nx

from osint_agents.graph.observation_schema import normalize_observation_payload
from osint_agents.utils.geo_hierarchy import (
    admin_chain_from_geo_path,
    semantic_depth_from_geo_path,
)


logger = logging.getLogger(__name__)


class NodeType:
    """Node kinds in the typed graph."""

    SLICE = "Slice"
    OBSERVATION = "Observation"
    HYPOTHESIS = "Hypothesis"


class EdgeType:
    """Relation kinds permitted by the CSG structural contract."""

    SUPPORTS = "Supports"      # Observation -> Hypothesis
    REFUTES = "Refutes"        # Observation -> Hypothesis
    DOMINATES = "Dominates"    # typed: Observation -> Observation or Hypothesis -> Hypothesis
    INHERITS = "Inherits"      # parent Hypothesis -> child Hypothesis


class DominanceType:
    """Scopes for the typed Dominates relation."""

    OBS = "obs"
    HYP = "hyp"


# Status values are recomputed by the deterministic graph-analysis layer.
ACTIVE = "ACTIVE"
WEAKENED = "WEAKENED"
REJECTED = "REJECTED"

VALID_HYPOTHESIS_STATUSES = {ACTIVE, WEAKENED, REJECTED}


def normalize_hypothesis_status(value: Any, default: str = WEAKENED) -> str:
    text = str(value or "").strip().upper()
    if not text:
        return default
    aliases = {
        "ACTIVE": ACTIVE,
        "OPEN": ACTIVE,
        "SUPPORTED": ACTIVE,
        "VIABLE": ACTIVE,
        "WEAKENED": WEAKENED,
        "TENTATIVE": WEAKENED,
        "UNEXPLORED": WEAKENED,
        "PENDING": WEAKENED,
        "CANDIDATE": WEAKENED,
        "REJECTED": REJECTED,
        "EXCLUDED": REJECTED,
    }
    return aliases.get(text, default)


@dataclass(frozen=True)
class GraphValidationIssue:
    """A structural contract violation in the CSG."""

    code: str
    message: str
    node_id: Optional[str] = None
    source_id: Optional[str] = None
    target_id: Optional[str] = None


class CognitiveStateGraph:
    """NetworkX-backed CSG with typed node/edge helpers and audit queries.

    Paper mapping:
      - Sec. 3.2: node and relation semantics.
      - Sec. 3.3: revocable graph updates and evidence deactivation.

    The graph uses a MultiDiGraph because multiple typed relations may exist
    between the same pair of nodes. Inactive relations remain serialized for
    auditability but are excluded from computational queries.
    """

    def __init__(self) -> None:
        self.g = nx.MultiDiGraph()
        self.current_round: int = 0
        self.halted: bool = False
        self.halt_reason: str = ""
        self._counters: Dict[str, "itertools.count[int]"] = {}

    # ------------------------------------------------------------------ #
    # ID generation
    # ------------------------------------------------------------------ #
    def _next_id(self, prefix: str) -> str:
        if prefix not in self._counters:
            self._counters[prefix] = itertools.count(1)
        return f"{prefix}_{next(self._counters[prefix])}"

    # ------------------------------------------------------------------ #
    # Node constructors
    # ------------------------------------------------------------------ #
    def add_slice(
        self,
        *,
        bbox: Optional[List[int]] = None,
        save_path: str = "",
        keyword: str = "",
        node_id: Optional[str] = None,
        **extra: Any,
    ) -> str:
        """Add or initialize an image-region node used to source observations."""
        nid = node_id or self._next_id("slice")
        self.g.add_node(
            nid,
            ntype=NodeType.SLICE,
            bbox=bbox or [],
            save_path=save_path,
            keyword=keyword,
            applied_tools=list(extra.pop("applied_tools", []) or []),
            enhanced_path=extra.pop("enhanced_path", None),
            **extra,
        )
        return nid

    def add_observation(
        self,
        *,
        content: Optional[Dict[str, Any]] = None,
        confidence_level: str = "MEDIUM",
        tool_name: str = "",
        source_slice_id: Optional[str] = None,
        semantics: str = "",
        cue_type: str = "other",
        geographic_scope: str = "",
        reasoning: str = "",
        node_id: Optional[str] = None,
        **extra: Any,
    ) -> str:
        """Add an atomic geographic observation using the canonical schema.

        Paper mapping:
          - Sec. 3.1-3.2: each observation carries a clue, cue category, and
            geographic constraint that can be linked independently to hypotheses.
        """
        nid = node_id or self._next_id("obs")
        normalized = normalize_observation_payload(
            observation_id=nid,
            content=content,
            confidence_level=confidence_level,
            tool_name=tool_name,
            source_slice_id=source_slice_id,
            semantics=semantics,
            cue_type=cue_type,
            geographic_scope=geographic_scope,
            reasoning=reasoning,
            obs_layer=extra.pop("obs_layer", extra.pop("obs_kind", "raw_visual")),
            obs_stage=extra.pop("obs_stage", "slice"),
        )
        self.g.add_node(
            nid,
            ntype=NodeType.OBSERVATION,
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
            **extra,
        )
        return nid

    def add_hypothesis(
        self,
        *,
        geo_path: List[str],
        description: str = "",
        status: str = WEAKENED,
        created_round: int = 0,
        parent_hyp_id: Optional[str] = None,
        node_id: Optional[str] = None,
        **extra: Any,
    ) -> str:
        """Add a candidate location hypothesis at a hierarchy level."""
        nid = node_id or self._next_id("hyp")
        self.g.add_node(
            nid,
            ntype=NodeType.HYPOTHESIS,
            geo_path=list(geo_path or []),
            description=description,
            status=normalize_hypothesis_status(status),
            created_round=created_round,
            parent_hyp_id=parent_hyp_id,
            retired=bool(extra.pop("retired", False)),
            active_in_competition=extra.pop("active_in_competition", True),
            **extra,
        )
        return nid

    # ------------------------------------------------------------------ #
    # Idempotency helpers
    # ------------------------------------------------------------------ #
    def has_node(self, nid: str) -> bool:
        return self.g.has_node(nid)

    @staticmethod
    def edge_is_computationally_present(data: Dict[str, Any]) -> bool:
        """True when an edge should exist for computation.

        Audited-away edges remain serialized as tombstones for visualization and
        traceability, but must behave as non-existent everywhere computation
        reads the graph.
        """
        return data.get("active", True) is not False

    @staticmethod
    def edge_is_tombstoned(data: Dict[str, Any]) -> bool:
        return not CognitiveStateGraph.edge_is_computationally_present(data)

    def iter_edges(
        self,
        *,
        include_tombstones: bool = False,
        keys: bool = False,
        data: bool = False,
    ):
        """Iterate over active relations, optionally including tombstones."""
        for edge in self.g.edges(keys=keys, data=True):
            payload = edge[-1]
            if not include_tombstones and not self.edge_is_computationally_present(payload):
                continue
            if keys and data:
                yield edge
            elif keys:
                u, v, key, _ = edge
                yield (u, v, key)
            elif data:
                u, v, d = edge
                yield (u, v, d)
            else:
                u, v, _ = edge
                yield (u, v)

    def has_edge_type(self, u: str, v: str, etype: str, *, active_only: bool = True) -> bool:
        if not self.g.has_edge(u, v):
            return False
        return any(
            d.get("etype") == etype and (not active_only or self.edge_is_computationally_present(d))
            for d in self.g.get_edge_data(u, v).values()
        )

    def has_dominance(
        self,
        u: str,
        v: str,
        dominance_type: Optional[str] = None,
        induced_by_obs: Optional[str] = None,
        *,
        active_only: bool = True,
    ) -> bool:
        """Check for a typed Dominates relation, optionally restricted to an observation."""
        if not self.g.has_edge(u, v):
            return False
        for d in self.g.get_edge_data(u, v).values():
            if d.get("etype") != EdgeType.DOMINATES:
                continue
            if active_only and not self.edge_is_computationally_present(d):
                continue
            actual_type = d.get("dominance_type") or d.get("dom_type") or d.get("type")
            if actual_type is None:
                actual_type = DominanceType.HYP if d.get("induced_by_obs") else DominanceType.OBS
            if dominance_type and actual_type != dominance_type:
                continue
            if induced_by_obs is not None and d.get("induced_by_obs") != induced_by_obs:
                continue
            return True
        return False

    def _edge_rebuild_blocked(self, u: str, v: str, etype: str) -> bool:
        if not self.g.has_edge(u, v):
            return False
        for data in self.g.get_edge_data(u, v).values():
            if data.get("etype") != etype:
                continue
            if self.edge_is_computationally_present(data):
                continue
            if data.get("block_rebuild") or data.get("deactivated_by") == "semantic_audit":
                return True
        return False

    def _dominance_rebuild_blocked(
        self,
        u: str,
        v: str,
        *,
        dominance_type: Optional[str] = None,
        induced_by_obs: Optional[str] = None,
    ) -> bool:
        if not self.g.has_edge(u, v):
            return False
        for data in self.g.get_edge_data(u, v).values():
            if data.get("etype") != EdgeType.DOMINATES:
                continue
            actual_type = data.get("dominance_type") or data.get("dom_type") or data.get("type")
            if actual_type is None:
                actual_type = DominanceType.HYP if data.get("induced_by_obs") else DominanceType.OBS
            if dominance_type and actual_type != dominance_type:
                continue
            if induced_by_obs is not None and data.get("induced_by_obs") != induced_by_obs:
                continue
            if self.edge_is_computationally_present(data) and not (
                data.get("block_rebuild") or data.get("deactivated_by") == "semantic_audit"
            ):
                continue
            if data.get("block_rebuild") or data.get("deactivated_by") == "semantic_audit":
                return True
        return False

    def update_node(self, nid: str, **attrs: Any) -> None:
        """Merge attributes onto an existing node (no-op if missing)."""
        if self.g.has_node(nid):
            for k, v in attrs.items():
                if v is not None:
                    if k in ("status", "asserted_status"):
                        v = normalize_hypothesis_status(v)
                    self.g.nodes[nid][k] = v

    @staticmethod
    def _semantic_chain(geo_path: List[str]) -> List[str]:
        chain: List[str] = []
        for entry in admin_chain_from_geo_path(geo_path):
            name = str(entry.get("name") or "").strip()
            if name:
                chain.append(name)
        return chain

    def is_semantic_parent_hypothesis(self, parent_hyp_id: str, child_geo_path: List[str]) -> bool:
        if not parent_hyp_id or not self.has_node(parent_hyp_id):
            return False
        parent = self.node(parent_hyp_id)
        if parent.get("ntype") != NodeType.HYPOTHESIS:
            return False
        parent_chain = self._semantic_chain(parent.get("geo_path") or [])
        child_chain = self._semantic_chain(child_geo_path or [])
        if not parent_chain or not child_chain or len(child_chain) <= len(parent_chain):
            return False
        return child_chain[: len(parent_chain)] == parent_chain

    def set_hypothesis_parent(
        self,
        child_hyp_id: str,
        parent_hyp_id: Optional[str],
        *,
        reasoning: str = "hypothesis refinement",
    ) -> None:
        """Set a hierarchy edge only when the parent semantically contains the child."""
        if not self.has_node(child_hyp_id):
            return
        for source_id, _, key, data in list(self.g.in_edges(child_hyp_id, keys=True, data=True)):
            if data.get("etype") == EdgeType.INHERITS:
                self.g.remove_edge(source_id, child_hyp_id, key=key)
        self.g.nodes[child_hyp_id]["parent_hyp_id"] = None
        if not parent_hyp_id:
            return
        child_geo_path = list(self.node(child_hyp_id).get("geo_path") or [])
        if not self.is_semantic_parent_hypothesis(parent_hyp_id, child_geo_path):
            logger.warning(
                "[CSG] reject invalid hypothesis parent: child=%s parent=%s child_geo_path=%s parent_geo_path=%s",
                child_hyp_id,
                parent_hyp_id,
                child_geo_path,
                self.node(parent_hyp_id).get("geo_path") if self.has_node(parent_hyp_id) else None,
            )
            return
        self.g.nodes[child_hyp_id]["parent_hyp_id"] = parent_hyp_id
        self.inherits(parent_hyp_id, child_hyp_id, reasoning=reasoning)

    # ------------------------------------------------------------------ #
    # Edge constructors: idempotent on (u, v, relation type)
    # ------------------------------------------------------------------ #
    def supports(self, obs_id: str, hyp_id: str, reasoning: str = "") -> None:
        """Record an Observation -> Hypothesis support relation."""
        if self.has_edge_type(obs_id, hyp_id, EdgeType.SUPPORTS):
            return
        if self._edge_rebuild_blocked(obs_id, hyp_id, EdgeType.SUPPORTS):
            logger.info("[CSG] blocked audited Supports rebuild: %s -> %s", obs_id, hyp_id)
            return
        self.g.add_edge(obs_id, hyp_id, etype=EdgeType.SUPPORTS, reasoning=reasoning, active=True)

    def refutes(self, obs_id: str, hyp_id: str, reasoning: str = "") -> None:
        """Record an Observation -> Hypothesis refutation relation."""
        if self.has_edge_type(obs_id, hyp_id, EdgeType.REFUTES):
            return
        if self._edge_rebuild_blocked(obs_id, hyp_id, EdgeType.REFUTES):
            logger.info("[CSG] blocked audited Refutes rebuild: %s -> %s", obs_id, hyp_id)
            return
        self.g.add_edge(obs_id, hyp_id, etype=EdgeType.REFUTES, reasoning=reasoning, active=True)

    def dominates(
        self,
        source_id: str,
        target_id: str,
        reasoning: str = "",
        round: int = 0,
        *,
        dominance_type: str = DominanceType.OBS,
        induced_by_obs: Optional[str] = None,
    ) -> None:
        """Record a typed priority relation asserted by the Critic.

        Observation dominance compares evidence items. Hypothesis dominance
        compares peer candidates and may record the observation that induced
        the comparison.
        """
        if self.has_dominance(
            source_id,
            target_id,
            dominance_type=dominance_type,
            induced_by_obs=induced_by_obs,
        ):
            return
        if self._dominance_rebuild_blocked(
            source_id,
            target_id,
            dominance_type=dominance_type,
            induced_by_obs=induced_by_obs,
        ):
            logger.info(
                "[CSG] blocked audited Dominates rebuild: %s -> %s type=%s induced_by=%s",
                source_id,
                target_id,
                dominance_type,
                induced_by_obs,
            )
            return
        self.g.add_edge(
            source_id,
            target_id,
            etype=EdgeType.DOMINATES,
            dominance_type=dominance_type,
            induced_by_obs=induced_by_obs,
            reasoning=reasoning,
            round=round,
            active=True,
        )

    def inherits(self, parent_hyp_id: str, child_hyp_id: str, reasoning: str = "") -> None:
        """Add one parent-to-child hierarchy relation after semantic validation."""
        # Normalize reversed inputs so the relation always points from the
        # coarser geographic hypothesis to the finer one.
        p_node = self.node(parent_hyp_id) if self.has_node(parent_hyp_id) else None
        c_node = self.node(child_hyp_id) if self.has_node(child_hyp_id) else None
        
        if p_node and c_node:
            p_chain = self._semantic_chain(p_node.get("geo_path") or [])
            c_chain = self._semantic_chain(c_node.get("geo_path") or [])
            if len(p_chain) > len(c_chain):
                # The supplied semantic levels were reversed; correct the
                # direction before checking for an existing relation.
                parent_hyp_id, child_hyp_id = child_hyp_id, parent_hyp_id

        # Keep one direction for a parent-child pair and remove a stale
        # reverse relation if one was serialized earlier.
        if self.has_edge_type(child_hyp_id, parent_hyp_id, EdgeType.INHERITS, active_only=False):
            for u, v, key, data in list(self.g.edges(keys=True, data=True)):
                if u == child_hyp_id and v == parent_hyp_id and data.get("etype") == EdgeType.INHERITS:
                    self.g.remove_edge(u, v, key=key)

        if self.has_edge_type(parent_hyp_id, child_hyp_id, EdgeType.INHERITS, active_only=False):
            return

        self.g.add_edge(
            parent_hyp_id,
            child_hyp_id,
            etype=EdgeType.INHERITS,
            reasoning=reasoning,
            active=True,
        )

    def obs_dominates(self, obs_a: str, obs_b: str, reasoning: str = "", round: int = 0) -> None:
        """Record that one observation outweighs another in a conflict."""
        self.dominates(
            obs_a,
            obs_b,
            reasoning=reasoning,
            round=round,
            dominance_type=DominanceType.OBS,
        )

    def hyp_dominates(
        self,
        hyp_a: str,
        hyp_b: str,
        *,
        induced_by_obs: str,
        reasoning: str = "",
        round: int = 0,
    ) -> None:
        """Record an observation-induced ordering between peer hypotheses."""
        self.dominates(
            hyp_a,
            hyp_b,
            reasoning=reasoning,
            round=round,
            dominance_type=DominanceType.HYP,
            induced_by_obs=induced_by_obs,
        )

    def deactivate_dominance(
        self,
        source_id: str,
        target_id: str,
        reason: str = "",
        *,
        block_rebuild: bool = False,
        deactivated_by: str = "",
        dominance_type: Optional[str] = None,
        induced_by_obs: Optional[str] = None,
    ) -> int:
        """Mark active Dominates edges between source and target inactive.

        When ``dominance_type`` and/or ``induced_by_obs`` are provided, only
        matching edges are deactivated (so obs and hyp variants on the same
        pair can be tombstoned independently). When both are ``None`` the
        compatibility behavior is preserved: every active Dominates edge between
        source and target is deactivated.
        """
        if not self.g.has_edge(source_id, target_id):
            return 0
        n = 0
        for data in self.g.get_edge_data(source_id, target_id).values():
            if data.get("etype") != EdgeType.DOMINATES:
                continue
            if not self.edge_is_computationally_present(data):
                continue
            if dominance_type is not None:
                actual = data.get("dominance_type") or data.get("dom_type") or data.get("type")
                if actual is None:
                    actual = DominanceType.HYP if data.get("induced_by_obs") else DominanceType.OBS
                if actual != dominance_type:
                    continue
            if induced_by_obs is not None and data.get("induced_by_obs") != induced_by_obs:
                continue
            data["active"] = False
            data["inactive_reason"] = reason
            if block_rebuild:
                data["block_rebuild"] = True
            if deactivated_by:
                data["deactivated_by"] = deactivated_by
            n += 1
        return n

    def deactivate_evidence_edge(
        self,
        obs_id: str,
        hyp_id: str,
        etype: str,
        reason: str = "",
        *,
        block_rebuild: bool = False,
        deactivated_by: str = "",
    ) -> int:
        """Mark active Supports/Refutes edges inactive.

        The relation is tombstoned rather than deleted so audit traces retain
        the original assertion and its deactivation reason.
        """
        if not self.g.has_edge(obs_id, hyp_id):
            return 0
        n = 0
        for data in self.g.get_edge_data(obs_id, hyp_id).values():
            if data.get("etype") == etype and self.edge_is_computationally_present(data):
                data["active"] = False
                data["inactive_reason"] = reason
                if block_rebuild:
                    data["block_rebuild"] = True
                if deactivated_by:
                    data["deactivated_by"] = deactivated_by
                n += 1
        return n

    def retire_hypothesis(self, hyp_id: str, reason: str = "") -> None:
        """Remove a hypothesis from competition without deleting its trace."""
        if not self.g.has_node(hyp_id):
            return
        self.update_node(
            hyp_id,
            retired=True,
            active_in_competition=False,
            retire_reason=reason,
        )

    def dominance_known(self, obs_a: str, obs_b: str) -> bool:
        """True if a Dominates edge exists between this pair (either order)."""
        return self.has_dominance(obs_a, obs_b, DominanceType.OBS) or self.has_dominance(
            obs_b, obs_a, DominanceType.OBS
        )

    def mark_compared(self, obs_a: str, obs_b: str) -> None:
        """Record that the Critic examined this pair (even if verdict was a tie)."""
        for x, y in ((obs_a, obs_b), (obs_b, obs_a)):
            if self.g.has_node(x):
                lst = self.g.nodes[x].setdefault("_critic_compared", [])
                if y not in lst:
                    lst.append(y)

    def mark_incomparable(
        self,
        source_id: str,
        target_id: str,
        *,
        relation_type: str = DominanceType.OBS,
        reason: str = "",
    ) -> None:
        """Record that two nodes were examined and should not force a dominance edge."""
        key = {
            "source_id": source_id,
            "target_id": target_id,
            "relation_type": relation_type,
            "reason": reason,
        }
        entries = self.g.graph.setdefault("incomparables", [])
        if key not in entries:
            entries.append(key)
        if relation_type == DominanceType.OBS:
            self.mark_compared(source_id, target_id)

    def accept_ambiguity(
        self,
        peer_key: str,
        *,
        alternatives: Optional[List[str]] = None,
        reasoning: str = "",
        reason: str = "",
    ) -> None:
        """Record an evidence-limited decision for an unresolved peer group."""
        r = reason or reasoning
        alts = list(alternatives or [])
        
        accepted = self.g.graph.setdefault("accepted_ambiguities", {})
        accepted[peer_key] = {
            "peer_key": peer_key,
            "alternatives": alts,
            "reason": r,
        }
        
        self.g.graph.setdefault("accepted_ambiguity_peer_keys", {})[peer_key] = {
            "alternatives": alts,
            "reasoning": r
        }

    def ambiguity_accepted(self, peer_key: str) -> bool:
        return peer_key in (self.g.graph.get("accepted_ambiguities") or {})

    def is_ambiguity_accepted(self, peer_key: str) -> bool:
        """True if the peer group is marked as accepted_ambiguity."""
        return peer_key in self.g.graph.get("accepted_ambiguity_peer_keys", {})

    def accept_depth_shortfall(
        self,
        hyp_id: str,
        *,
        actual_depth: int,
        target_depth: int,
        reasoning: str = "",
        reason: str = "",
    ) -> None:
        """Record that a hypothesis cannot reach the requested hierarchy depth."""
        r = reason or reasoning
        accepted = self.g.graph.setdefault("accepted_depth_shortfalls", {})
        accepted[hyp_id] = {
            "hyp_id": hyp_id,
            "actual_depth": actual_depth,
            "target_depth": target_depth,
            "reason": r,
        }
        self.update_node(
            hyp_id,
            accepted_depth_shortfall=True,
            depth_shortfall_reason=r or None,
            depth_shortfall_reasoning=r or None,
        )

    def depth_shortfall_accepted(self, hyp_id: str) -> bool:
        return hyp_id in (self.g.graph.get("accepted_depth_shortfalls") or {})

    def comparison_settled(self, obs_a: str, obs_b: str) -> bool:
        """True if Critic ruled (Dominates edge OR tie marker)."""
        if self.dominance_known(obs_a, obs_b):
            return True
        if self.g.has_node(obs_a) and obs_b in (self.g.nodes[obs_a].get("_critic_compared") or []):
            return True
        return False

    def hyp_dominance_known(self, hyp_a: str, hyp_b: str, induced_by_obs: str) -> bool:
        """True if a hyp Dominates edge exists between this pair (either order) induced by obs."""
        return self.has_dominance(hyp_a, hyp_b, DominanceType.HYP, induced_by_obs=induced_by_obs) or \
               self.has_dominance(hyp_b, hyp_a, DominanceType.HYP, induced_by_obs=induced_by_obs)

    def mark_hyp_compared(self, hyp_a: str, hyp_b: str, induced_by_obs: str) -> None:
        """Record that the Critic examined this pair under this obs context."""
        key = f"hyp_compared_{induced_by_obs}"
        for x, y in ((hyp_a, hyp_b), (hyp_b, hyp_a)):
            if self.g.has_node(x):
                lst = self.g.nodes[x].setdefault(key, [])
                if y not in lst:
                    lst.append(y)

    def hyp_comparison_settled(self, hyp_a: str, hyp_b: str, induced_by_obs: str) -> bool:
        """True if Critic ruled (Dominates edge OR tie marker)."""
        if self.hyp_dominance_known(hyp_a, hyp_b, induced_by_obs):
            return True
        key = f"hyp_compared_{induced_by_obs}"
        if self.g.has_node(hyp_a) and hyp_b in (self.g.nodes[hyp_a].get(key) or []):
            return True
        return False

    # ------------------------------------------------------------------ #
    # Queries
    # ------------------------------------------------------------------ #
    def nodes_of(self, ntype: str) -> List[str]:
        """Return node ids with the requested CSG node type."""
        return [n for n, d in self.g.nodes(data=True) if d.get("ntype") == ntype]

    def node(self, nid: str) -> Dict[str, Any]:
        return dict(self.g.nodes[nid]) if self.g.has_node(nid) else {}

    def hypotheses(self, *, include_retired: bool = False) -> List[str]:
        out = self.nodes_of(NodeType.HYPOTHESIS)
        if include_retired:
            return out
        return [hid for hid in out if not self.node(hid).get("retired", False)]

    def observations(self) -> List[str]:
        return self.nodes_of(NodeType.OBSERVATION)

    def observations_for(self, hyp_id: str, etype: str) -> List[str]:
        """Observation ids connected to hyp_id via Supports/Refutes."""
        out: List[str] = []
        for u, v, d in self.g.in_edges(hyp_id, data=True):
            if d.get("etype") == etype and self.edge_is_computationally_present(d):
                out.append(u)
        return out

    def supports_of(self, hyp_id: str) -> List[str]:
        return self.observations_for(hyp_id, EdgeType.SUPPORTS)

    def refutes_of(self, hyp_id: str) -> List[str]:
        return self.observations_for(hyp_id, EdgeType.REFUTES)

    def children_of(self, parent_hyp_id: str) -> List[str]:
        return [
            hid
            for hid in self.hypotheses()
            if self.node(hid).get("parent_hyp_id") == parent_hyp_id
        ]

    def parent_of(self, child_hyp_id: str) -> Optional[str]:
        node = self.node(child_hyp_id)
        parent = node.get("parent_hyp_id")
        return str(parent) if parent else None

    def peer_key(self, hyp_id: str) -> str:
        """Return the peer-group key defined by parent and semantic depth."""
        h = self.node(hyp_id)
        parent = h.get("parent_hyp_id") or "__root__"
        depth = semantic_depth_from_geo_path(h.get("geo_path") or [])
        return f"{parent}::depth{depth}"

    def peer_group(self, hyp_id: str) -> List[str]:
        key = self.peer_key(hyp_id)
        return [hid for hid in self.hypotheses() if self.peer_key(hid) == key]

    def peer_groups(self, *, active_only: bool = False) -> Dict[str, List[str]]:
        """Return hypotheses grouped by the Sec. 3.2 peer-comparison unit.

        A peer group is identified by same parent_hyp_id and same geo_path depth.
        When active_only is true, rejected hypotheses are omitted.
        """
        groups: Dict[str, List[str]] = {}
        for hid in self.hypotheses():
            if active_only and (
                self.node(hid).get("status") == REJECTED
                or self.node(hid).get("retired", False)
                or self.node(hid).get("active_in_competition") is False
            ):
                continue
            groups.setdefault(self.peer_key(hid), []).append(hid)
        return {k: sorted(v) for k, v in sorted(groups.items())}

    def active_peer_groups(self) -> Dict[str, List[str]]:
        return self.peer_groups(active_only=True)

    def active_hypotheses(self) -> List[str]:
        return [
            hid
            for hid in self.hypotheses()
            if self.node(hid).get("status") != REJECTED
            and not self.node(hid).get("retired", False)
            and self.node(hid).get("active_in_competition") is not False
        ]

    def dominates_pairs(self, dominance_type: Optional[str] = None) -> List[Tuple[str, str]]:
        out: List[Tuple[str, str]] = []
        for u, v, d in self.iter_edges(data=True):
            if d.get("etype") != EdgeType.DOMINATES:
                continue
            actual_type = d.get("dominance_type") or d.get("dom_type") or d.get("type")
            if actual_type is None:
                actual_type = DominanceType.HYP if d.get("induced_by_obs") else DominanceType.OBS
            if dominance_type and actual_type != dominance_type:
                continue
            if d.get("etype") == EdgeType.DOMINATES:
                out.append((u, v))
        return out

    def trace(self, hyp_id: str) -> Dict[str, Any]:
        """Return the hypothesis evidence trace through observations and slices."""
        chain: Dict[str, Any] = {"hypothesis": self.node(hyp_id), "supports": [], "refutes": []}
        for etype, bucket in ((EdgeType.SUPPORTS, "supports"), (EdgeType.REFUTES, "refutes")):
            for obs_id in self.observations_for(hyp_id, etype):
                obs_data = self.node(obs_id)
                slice_id = obs_data.get("source_slice_id")
                entry = {
                    "observation_id": obs_id,
                    "semantics": obs_data.get("semantics"),
                    "cue_type": obs_data.get("cue_type"),
                    "confidence_level": obs_data.get("confidence_level"),
                    "slice_id": slice_id,
                    "slice": self.node(slice_id) if slice_id else None,
                    "observation": obs_data,
                }
                chain[bucket].append(entry)
        return chain

    # ------------------------------------------------------------------ #
    # Serialization
    # ------------------------------------------------------------------ #
    def to_dict(self) -> Dict[str, Any]:
        """Serialize nodes, relations, decisions, and audit metadata."""
        return {
            "current_round": self.current_round,
            "halted": self.halted,
            "halt_reason": self.halt_reason,
            "accepted_ambiguity_peer_keys": self.g.graph.get("accepted_ambiguity_peer_keys", {}),
            "accepted_ambiguities": self.g.graph.get("accepted_ambiguities", {}),
            "accepted_depth_shortfalls": self.g.graph.get("accepted_depth_shortfalls", {}),
            "incomparables": self.g.graph.get("incomparables", []),
            "nodes": [
                {"id": n, **{k: v for k, v in d.items()}}
                for n, d in self.g.nodes(data=True)
            ],
            "edges": [
                {"source": u, "target": v, **{k: val for k, val in d.items()}}
                for u, v, d in self.g.edges(data=True)
            ],
            "stats": self.stats(),
        }

    def validate_structure(self) -> List[GraphValidationIssue]:
        """Validate the minimal CSG language.

        The graph is intentionally small: Slice / Observation / Hypothesis nodes
        and Supports / Refutes / Dominates edges. This method checks only that
        structural contract; it does not judge evidence quality.
        """
        issues: List[GraphValidationIssue] = []
        valid_node_types = {NodeType.SLICE, NodeType.OBSERVATION, NodeType.HYPOTHESIS}
        for nid, data in self.g.nodes(data=True):
            ntype = data.get("ntype")
            if ntype not in valid_node_types:
                issues.append(
                    GraphValidationIssue(
                        "UNKNOWN_NODE_TYPE",
                        f"node has unsupported ntype={ntype!r}",
                        node_id=nid,
                    )
                )
                continue
            if ntype == NodeType.HYPOTHESIS:
                geo_path = data.get("geo_path")
                if not isinstance(geo_path, list):
                    issues.append(
                        GraphValidationIssue(
                            "INVALID_GEO_PATH",
                            "hypothesis geo_path must be a list",
                            node_id=nid,
                        )
                    )
                status = data.get("status")
                if status is not None and normalize_hypothesis_status(status, str(status)) not in VALID_HYPOTHESIS_STATUSES:
                    issues.append(
                        GraphValidationIssue(
                            "INVALID_HYPOTHESIS_STATUS",
                            f"unsupported hypothesis status={status!r}",
                            node_id=nid,
                        )
                    )
                parent = data.get("parent_hyp_id")
                if parent and not self.g.has_node(parent):
                    issues.append(
                        GraphValidationIssue(
                            "MISSING_PARENT_HYPOTHESIS",
                            "parent_hyp_id does not exist",
                            node_id=nid,
                            target_id=str(parent),
                        )
                    )
                elif parent and self.g.nodes[parent].get("ntype") != NodeType.HYPOTHESIS:
                    issues.append(
                        GraphValidationIssue(
                            "INVALID_PARENT_HYPOTHESIS",
                            "parent_hyp_id must reference a Hypothesis",
                            node_id=nid,
                            target_id=str(parent),
                        )
                    )
                support_ids = self.supports_of(nid)
                refute_ids = self.refutes_of(nid)
                if refute_ids and not support_ids:
                    issues.append(
                        GraphValidationIssue(
                            "REFUTE_ONLY_HYPOTHESIS",
                            "non-empty refutes with no supports violates the hypothesis birth contract",
                            node_id=nid,
                        )
                    )
            elif ntype == NodeType.OBSERVATION:
                source_slice = data.get("source_slice_id")
                if source_slice and not self.g.has_node(source_slice):
                    issues.append(
                        GraphValidationIssue(
                            "MISSING_SOURCE_SLICE",
                            "source_slice_id does not exist",
                            node_id=nid,
                            target_id=str(source_slice),
                        )
                    )
                elif source_slice and self.g.nodes[source_slice].get("ntype") != NodeType.SLICE:
                    issues.append(
                        GraphValidationIssue(
                            "INVALID_SOURCE_SLICE",
                            "source_slice_id must reference a Slice",
                            node_id=nid,
                            target_id=str(source_slice),
                        )
                    )

        for u, v, data in self.iter_edges(data=True):
            etype = data.get("etype")
            utype = self.g.nodes.get(u, {}).get("ntype")
            vtype = self.g.nodes.get(v, {}).get("ntype")
            if etype in (EdgeType.SUPPORTS, EdgeType.REFUTES):
                if utype != NodeType.OBSERVATION or vtype != NodeType.HYPOTHESIS:
                    issues.append(
                        GraphValidationIssue(
                            "INVALID_EVIDENCE_EDGE",
                            f"{etype} must connect Observation -> Hypothesis",
                            source_id=u,
                            target_id=v,
                        )
                    )
            elif etype == EdgeType.DOMINATES:
                actual_type = data.get("dominance_type") or data.get("dom_type") or data.get("type")
                if actual_type is None:
                    actual_type = DominanceType.HYP if data.get("induced_by_obs") else DominanceType.OBS
                if actual_type == DominanceType.OBS:
                    if utype != NodeType.OBSERVATION or vtype != NodeType.OBSERVATION:
                        issues.append(
                            GraphValidationIssue(
                                "INVALID_OBS_DOMINANCE",
                                "observation dominance must connect Observation -> Observation",
                                source_id=u,
                                target_id=v,
                            )
                        )
                elif actual_type == DominanceType.HYP:
                    if utype != NodeType.HYPOTHESIS or vtype != NodeType.HYPOTHESIS:
                        issues.append(
                            GraphValidationIssue(
                                "INVALID_HYP_DOMINANCE",
                                "hypothesis dominance must connect Hypothesis -> Hypothesis",
                                source_id=u,
                                target_id=v,
                            )
                        )
                    induced = data.get("induced_by_obs")
                    if induced and not self.g.has_node(induced):
                        issues.append(
                            GraphValidationIssue(
                                "MISSING_INDUCING_OBSERVATION",
                                "hypothesis dominance induced_by_obs does not exist",
                                source_id=u,
                                target_id=v,
                                node_id=str(induced),
                            )
                        )
                    elif induced and self.g.nodes[induced].get("ntype") != NodeType.OBSERVATION:
                        issues.append(
                            GraphValidationIssue(
                                "INVALID_INDUCING_OBSERVATION",
                                "induced_by_obs must reference an Observation",
                                source_id=u,
                                target_id=v,
                                node_id=str(induced),
                            )
                        )
                else:
                    issues.append(
                        GraphValidationIssue(
                            "UNKNOWN_DOMINANCE_TYPE",
                            f"unsupported dominance_type={actual_type!r}",
                            source_id=u,
                            target_id=v,
                        )
                    )
            else:
                issues.append(
                    GraphValidationIssue(
                        "UNKNOWN_EDGE_TYPE",
                        f"edge has unsupported etype={etype!r}",
                        source_id=u,
                        target_id=v,
                    )
                )
        return issues

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "CognitiveStateGraph":
        """Rebuild a CSG from :meth:`to_dict` output."""
        csg = cls()
        csg.current_round = int(data.get("current_round", 0) or 0)
        csg.halted = bool(data.get("halted", False))
        csg.halt_reason = str(data.get("halt_reason", "") or "")
        csg.g.graph["accepted_ambiguity_peer_keys"] = data.get("accepted_ambiguity_peer_keys", {})
        for raw in data.get("nodes") or []:
            if not isinstance(raw, dict) or not raw.get("id"):
                continue
            attrs = {k: v for k, v in raw.items() if k != "id"}
            ntype = attrs.pop("ntype", None)
            csg.g.add_node(raw["id"], ntype=ntype, **attrs)
        for raw in data.get("edges") or []:
            if not isinstance(raw, dict):
                continue
            u, v = raw.get("source"), raw.get("target")
            if not u or not v:
                continue
            attrs = {k: val for k, val in raw.items() if k not in ("source", "target")}
            csg.g.add_edge(u, v, **attrs)
        return csg

    def stats(self) -> Dict[str, int]:
        """Return counts for active and tombstoned graph records."""
        counts: Dict[str, int] = {}
        for _, d in self.g.nodes(data=True):
            t = d.get("ntype", "?")
            counts[t] = counts.get(t, 0) + 1
        counts["edges"] = sum(1 for _ in self.iter_edges(data=True))
        counts["tombstoned_edges"] = self.g.number_of_edges() - counts["edges"]
        return counts
