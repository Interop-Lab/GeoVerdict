"""
Deterministic graph-analysis engine for the Cognitive State Graph.

No LLM calls are made here. The module computes hypothesis status, priority
closure, peer champions, open issues, and convergence from active CSG topology.

Paper mapping:
  - Sec. 3.2: Supports, Refutes, and Dominates are read as typed relations.
  - Sec. 3.3: status recomputation, champion selection, open issues, and
    termination tests.
  - ``_factual_conflicts``, ``_cycle_conflicts``, ``_peer_tie_conflicts``, and
    ``_resolution_conflicts`` implement Conflict, Cycle, Tie, and Refine.
  - ``_compute_peer_converged`` implements the unique-champion condition.
  - ``_convergence`` implements the stopping test summarized in Algorithm 1.
  - ``analysis/verify_verdict_readiness.py`` audits saved final states against
    Proposition 1 without reusing this live engine.
"""

from __future__ import annotations

import os
from functools import cmp_to_key
from dataclasses import dataclass, field, asdict
from typing import Any, Dict, List, Optional, Set

from osint_agents.graph.csg import (
    CognitiveStateGraph,
    ACTIVE,
    WEAKENED,
    REJECTED,
    EdgeType,
)
from osint_agents.utils.geo_hierarchy import semantic_depth_from_geo_path
from osint_agents.graph.domination import (
    DOM_HYP,
    DOM_OBS,
    DominanceClosure,
    build_all_closures,
    obs_dominates_all,
)
from osint_agents.graph.ced import (
    derive_competition_pairs,
    compute_potentials,
    ced_update,
    stable_explanation_set,
    compute_disc_gap,
    value_actions,
    l_inf_norm,
    write_potentials_to_hypotheses,
    PHI_EPSILON,
)

MAX_ISSUE_REEVALS = int(os.environ.get("OSINT_MAX_ISSUE_REEVALS", os.environ.get("OSINT_MAX_CONFLICT_REEVALS", "3")))
MAX_CONFLICT_REEVALS = MAX_ISSUE_REEVALS
TARGET_DEPTH = int(os.environ.get("OSINT_TARGET_GEO_DEPTH", "6"))
DEFAULT_DISAMBIGUATION_CUES = (
    "license_plate",
    "text_sign",
    "road_sign",
    "storefront",
    "architecture",
    "vegetation",
    "terrain",
)



def _int_env(name: str, default: int) -> int:
    try:
        return int(os.environ.get(name, str(default)))
    except (TypeError, ValueError):
        return default


@dataclass
class HypothesisAnalysis:
    """Derived status record for one hypothesis in a graph snapshot.

    Paper mapping:
      - Sec. 3.3: status is ACTIVE, WEAKENED, or REJECTED after comparing
        supports and refutations under observation priority.
    """

    hyp_id: str
    geo_path: List[str]
    status: str
    status_reason: str = ""
    support_count: int = 0
    effective_support_count: int = 0
    unsuppressed_refutes: List[str] = field(default_factory=list)
    suppressed_refutes: List[Dict[str, Any]] = field(default_factory=list)
    cue_type_coverage: List[str] = field(default_factory=list)
    is_dominated: bool = False
    dominated_by: List[str] = field(default_factory=list)
    phi: float = 0.0

    @property
    def all_refutes_suppressed(self) -> bool:
        return len(self.unsuppressed_refutes) == 0


@dataclass
class GraphSnapshot:
    """Deterministic analysis result for one CSG round.

    The snapshot is the scheduler-facing view of the graph: it records current
    priority closures, per-hypothesis status, peer convergence, open issues,
    and termination state.
    """

    round: int
    obs_closure: Optional[DominanceClosure] = None
    hyp_closure: Optional[DominanceClosure] = None
    cycles: List[Dict[str, Any]] = field(default_factory=list)
    closure_delta: int = 0
    champion_changed: bool = False
    ranking: List[str] = field(default_factory=list)
    per_hypothesis: Dict[str, HypothesisAnalysis] = field(default_factory=dict)
    inferred_hyp_dominance: List[Dict[str, Any]] = field(default_factory=list)
    peer_converged: Dict[str, bool] = field(default_factory=dict)
    open_conflicts: List[Dict[str, Any]] = field(default_factory=list)
    open_issues: List[Dict[str, Any]] = field(default_factory=list)
    disc_gap: List[Dict[str, Any]] = field(default_factory=list)
    competition_pairs: List[Dict[str, Any]] = field(default_factory=list)
    stable_explanation_set: List[str] = field(default_factory=list)
    phi_delta: float = float("inf")
    action_values: List[Dict[str, Any]] = field(default_factory=list)
    should_stop: bool = False
    stop_reason: str = ""
    stagnation_count: int = 0

    def top(self) -> Optional[str]:
        return self.ranking[0] if self.ranking else None

    def to_dict(self) -> Dict[str, Any]:
        return {
            "round": self.round,
            "obs_closure": self.obs_closure.to_dict() if self.obs_closure else {},
            "hyp_closure": self.hyp_closure.to_dict() if self.hyp_closure else {},
            "cycles": self.cycles,
            "closure_delta": self.closure_delta,
            "champion_changed": self.champion_changed,
            "ranking": self.ranking,
            "per_hypothesis": {k: asdict(v) for k, v in self.per_hypothesis.items()},
            "inferred_hyp_dominance": self.inferred_hyp_dominance,
            "peer_converged": self.peer_converged,
            "open_conflicts": self.open_conflicts,
            "open_issues": self.open_issues or self.open_conflicts,
            "disc_gap": self.disc_gap,
            "competition_pairs": self.competition_pairs,
            "stable_explanation_set": self.stable_explanation_set,
            "phi_delta": self.phi_delta,
            "action_values": self.action_values,
            "should_stop": self.should_stop,
            "stop_reason": self.stop_reason,
            "stagnation_count": self.stagnation_count,
        }


_UNKNOWN_TOKENS = frozenset({"unknown", "none", "null", "?", "n/a", ""})


def _geo_path_actionable(geo_path: List[str]) -> bool:
    if not geo_path:
        return False
    parts = [str(p).strip() for p in geo_path if p and str(p).strip()]
    if not parts:
        return False
    if parts[0].lower() in _UNKNOWN_TOKENS:
        return False
    if len(parts) >= 3:
        return parts[-1].lower() not in _UNKNOWN_TOKENS
    if len(parts) == 2:
        return parts[1].lower() not in _UNKNOWN_TOKENS
    return False


def _hyp_id_is_fallback(hid: str, hdata: Dict[str, Any]) -> bool:
    if str(hid).startswith("fallback"):
        return True
    if hdata.get("is_fallback"):
        return True
    path = hdata.get("geo_path") or []
    return bool(path) and str(path[0]).lower() in _UNKNOWN_TOKENS


def effective_supports(csg: CognitiveStateGraph, hyp_id: str) -> List[str]:
    """Return direct supports plus inherited macro-level parent supports.

    Paper mapping:
      - Sec. 3.2: Inherits links allow a child hypothesis to retain applicable
        coarser evidence from its parent.
    """
    seen: Set[str] = set()
    out: List[str] = []

    def _collect(hid: str, inherit: bool) -> None:
        for obs_id in csg.supports_of(hid):
            if obs_id in seen:
                continue
            obs = csg.node(obs_id)
            hyp = csg.node(hid)
            hyp_depth = semantic_depth_from_geo_path(hyp.get("geo_path") or [])
            # Inherit only provincial-and-above scope observations from parent
            if inherit and hyp_depth > 2:
                scope = str(obs.get("geographic_scope") or "")
                if scope and scope not in ("macro", "region_scope"):
                    cue = obs.get("cue_type") or ""
                    if cue not in ("region_scope", "bootstrap_meta"):
                        continue
            seen.add(obs_id)
            out.append(obs_id)

    cur: Optional[str] = hyp_id
    first = True
    while cur:
        _collect(cur, inherit=not first)
        parent = csg.node(cur).get("parent_hyp_id")
        cur = str(parent) if parent else None
        first = False
    return out





def _obs_pair_signature(csg: CognitiveStateGraph, obs_id: str, h1: str, h2: str) -> Dict[str, bool]:
    """Return explicit edge flags between one observation and two hypotheses.

    Only Supports and Refutes edges are inspected. Semantic comparisons that
    are not represented by typed edges must be asserted by the Critic through
    Dominates relations.
    """
    return {
        "supports_h1": obs_id in csg.supports_of(h1),
        "supports_h2": obs_id in csg.supports_of(h2),
        "refutes_h1":  obs_id in csg.refutes_of(h1),
        "refutes_h2":  obs_id in csg.refutes_of(h2),
    }


def _infer_pairwise_hyp_dominance(
    csg: CognitiveStateGraph,
    snap: GraphSnapshot,
    stronger_hyp_id: str,
    weaker_hyp_id: str,
) -> List[Dict[str, Any]]:
    """Infer peer-hypothesis ordering from support dominance.

    Paper mapping:
      - Sec. 3.3: peer candidates are compared only when recorded support
        evidence can outweigh the rival's support under observation priority.
    """
    supp_strong = csg.supports_of(stronger_hyp_id)
    supp_weak = csg.supports_of(weaker_hyp_id)

    if not supp_strong:
        return []

    # Case 1a
    if not supp_weak:
        return [
            {
                "mode": "inferred_supp_empty",
                "reasoning": f"Hypothesis {stronger_hyp_id} has support while {weaker_hyp_id} has none.",
            }
        ]

    # Case 1b
    reasons = []
    for ob in supp_weak:
        dominated_by = None
        for oa in supp_strong:
            if snap.obs_closure and snap.obs_closure.reaches(oa, ob):
                dominated_by = oa
                break
        if dominated_by is None:
            return []
        reasons.append(
            {
                "mode": "support_refute",
                "induced_by_obs": ob,
                "source_obs_id": dominated_by,
            }
        )
    return reasons


def _get_active_hyp_dominance_edges(csg: CognitiveStateGraph, u: str, v: str) -> List[Dict[str, Any]]:
    """Return active hypothesis-level priority edges from u to v."""
    edges = []
    if not csg.g.has_edge(u, v):
        return edges
    for key, data in csg.g[u][v].items():
        if data.get("active") and data.get("etype") == EdgeType.DOMINATES:
            raw = data.get("dominance_type") or data.get("dom_type") or data.get("type")
            actual_type = raw if raw else (DOM_HYP if data.get("induced_by_obs") else DOM_OBS)
            if actual_type == DOM_HYP:
                edges.append(data)
    return edges


def _compute_explicit_hyp_dominance(
    csg: CognitiveStateGraph,
    snap: GraphSnapshot,
    a: str,
    b: str,
) -> tuple[bool, bool]:
    """Calculate explicit hypothesis dominance in both directions.

    Bidirectional explicit judgments are resolved only if their inducing
    observations are ordered by the observation-priority closure.
    """
    status_a = snap.per_hypothesis[a].status
    status_b = snap.per_hypothesis[b].status

    edges_ab = _get_active_hyp_dominance_edges(csg, a, b)
    edges_ba = _get_active_hyp_dominance_edges(csg, b, a)

    r_exp_a_b = False
    r_exp_b_a = False

    if edges_ab and not edges_ba:
        r_exp_a_b = True
    elif edges_ba and not edges_ab:
        r_exp_b_a = True
    elif edges_ab and edges_ba:
        # Rule 3
        induced_ab = {e.get("induced_by_obs") for e in edges_ab if e.get("induced_by_obs")}
        induced_ba = {e.get("induced_by_obs") for e in edges_ba if e.get("induced_by_obs")}
        if induced_ab and induced_ba:
            # Check a_R3_b
            a_R3_b = all(
                any(snap.obs_closure.reaches(ox, op) for ox in induced_ab)
                for op in induced_ba
            )
            # Check b_R3_a
            b_R3_a = all(
                any(snap.obs_closure.reaches(ox, op) for ox in induced_ba)
                for op in induced_ab
            )
            r_exp_a_b = a_R3_b and not b_R3_a
            r_exp_b_a = b_R3_a and not a_R3_b

    # Enforce Rule 0b: WEAKENED ceiling
    if status_a == WEAKENED:
        r_exp_a_b = False
    if status_b == WEAKENED:
        r_exp_b_a = False

    return r_exp_a_b, r_exp_b_a


def _build_inferred_hyp_dominance(
    csg: CognitiveStateGraph,
    snap: GraphSnapshot,
) -> Dict[tuple[str, str], List[Dict[str, Any]]]:
    """Build observation-induced hypothesis priority inside each peer group."""
    inferred: Dict[tuple[str, str], List[Dict[str, Any]]] = {}
    entries: List[Dict[str, Any]] = []
    
    for peer_key, group in csg.active_peer_groups().items():
        if len(group) < 2:
            continue
        for idx, hyp_a in enumerate(group):
            for hyp_b in group[idx + 1 :]:
                status_a = snap.per_hypothesis[hyp_a].status
                status_b = snap.per_hypothesis[hyp_b].status
                
                # Rejected hypotheses are handled by the combined ordering
                # floor rather than observation-induced priority.
                if status_a == REJECTED or status_b == REJECTED:
                    continue
                # Two weakened candidates still have unresolved refutations.
                if status_a == WEAKENED and status_b == WEAKENED:
                    continue
                
                reasons_ab = _infer_pairwise_hyp_dominance(csg, snap, hyp_a, hyp_b)
                reasons_ba = _infer_pairwise_hyp_dominance(csg, snap, hyp_b, hyp_a)
                
                r_obs_a_b = bool(reasons_ab) and not bool(reasons_ba)
                r_obs_b_a = bool(reasons_ba) and not bool(reasons_ab)
                
                # A weakened hypothesis cannot dominate a peer by inferred
                # support priority until its standing refutations are resolved.
                if status_a == WEAKENED:
                    r_obs_a_b = False
                if status_b == WEAKENED:
                    r_obs_b_a = False
                
                if r_obs_a_b:
                    inferred[(hyp_a, hyp_b)] = reasons_ab
                    entries.append(
                        {
                            "source": hyp_a,
                            "target": hyp_b,
                            "peer_key": peer_key,
                            "reasons": reasons_ab,
                        }
                    )
                elif r_obs_b_a:
                    inferred[(hyp_b, hyp_a)] = reasons_ba
                    entries.append(
                        {
                            "source": hyp_b,
                            "target": hyp_a,
                            "peer_key": peer_key,
                            "reasons": reasons_ba,
                        }
                    )
    snap.inferred_hyp_dominance = entries
    snap._inferred_hyp_dominance = inferred
    return inferred


def _build_combined_hyp_reachability(
    csg: CognitiveStateGraph,
    snap: GraphSnapshot,
) -> Dict[str, Set[str]]:
    """Merge explicit and inferred hypothesis priority into a partial order."""
    import networkx as nx
    
    direct_dom = nx.DiGraph()
    direct_dom.add_nodes_from(csg.hypotheses())
    
    for peer_key, group in csg.active_peer_groups().items():
        if len(group) < 2:
            continue
        for idx, hyp_a in enumerate(group):
            for hyp_b in group[idx + 1 :]:
                status_a = snap.per_hypothesis[hyp_a].status
                status_b = snap.per_hypothesis[hyp_b].status
                
                # Rejected hypotheses sit below any non-rejected peer.
                if status_a == REJECTED and status_b == REJECTED:
                    continue
                elif status_b == REJECTED:
                    direct_dom.add_edge(hyp_a, hyp_b)
                    continue
                elif status_a == REJECTED:
                    direct_dom.add_edge(hyp_b, hyp_a)
                    continue
                
                # Two weakened candidates cannot produce a unique champion.
                if status_a == WEAKENED and status_b == WEAKENED:
                    continue
                
                # Infer ordering from support evidence under observation closure.
                reasons_ab = _infer_pairwise_hyp_dominance(csg, snap, hyp_a, hyp_b)
                reasons_ba = _infer_pairwise_hyp_dominance(csg, snap, hyp_b, hyp_a)
                
                r_obs_a_b = bool(reasons_ab) and not bool(reasons_ba)
                r_obs_b_a = bool(reasons_ba) and not bool(reasons_ab)
                
                # Weakened hypotheses cannot win by inferred support priority.
                if status_a == WEAKENED:
                    r_obs_a_b = False
                if status_b == WEAKENED:
                    r_obs_b_a = False
                
                # Add explicit Critic judgments.
                r_exp_a_b, r_exp_b_a = _compute_explicit_hyp_dominance(csg, snap, hyp_a, hyp_b)

                # Explicit judgments can confirm or break ties in inferred
                # ordering; contradictions remain unresolved.
                a_dominates_b = False
                b_dominates_a = False
                
                if r_obs_a_b:
                    if r_exp_a_b or (not r_exp_a_b and not r_exp_b_a):
                        a_dominates_b = True
                elif r_obs_b_a:
                    if r_exp_b_a or (not r_exp_b_a and not r_exp_a_b):
                        b_dominates_a = True
                else:
                    if r_exp_a_b:
                        a_dominates_b = True
                    elif r_exp_b_a:
                        b_dominates_a = True
                
                if a_dominates_b:
                    direct_dom.add_edge(hyp_a, hyp_b)
                if b_dominates_a:
                    direct_dom.add_edge(hyp_b, hyp_a)
                    
    # Champion tests use transitive priority, matching the paper's closure.
    tc = nx.transitive_closure(direct_dom, reflexive=False)
    
    reachable: Dict[str, Set[str]] = {}
    for node in tc.nodes():
        reachable[node] = set(tc.successors(node))
        
    snap._combined_hyp_reachable = reachable
    return reachable


def _hyp_reaches(snap: GraphSnapshot, source: str, target: str) -> bool:
    return target in getattr(snap, "_combined_hyp_reachable", {}).get(source, set())


def _classify_refute(
    csg: CognitiveStateGraph,
    refute_id: str,
    support_ids: List[str],
    obs_closure: DominanceClosure,
) -> tuple[str, Optional[str]]:
    """Classify a refutation under observation-priority closure.

    Paper mapping:
      - Sec. 3.3: a refutation is suppressed when a support outweighs it; it
        overrides when it outweighs every support.
    """
    for s in support_ids:
        if obs_closure.reaches(s, refute_id):
            return "suppressed", s
    if support_ids and obs_dominates_all(csg, refute_id, support_ids, obs_closure):
        return "overriding", None
    return "unsuppressed", None


def _derive_status(
    hard_excluded: bool,
    support_count: int,
    unsuppressed_refutes: List[str],
    has_overriding_refute: bool,
) -> tuple[str, str]:
    """Derive ACTIVE, WEAKENED, or REJECTED from current evidence state."""
    if hard_excluded:
        return REJECTED, "externally rejected/excluded"
    if has_overriding_refute:
        return REJECTED, "a refute strictly dominates all supports"
    if support_count == 0 and unsuppressed_refutes:
        return REJECTED, "refuted without any supporting observation"
    if unsuppressed_refutes:
        return WEAKENED, f"{len(unsuppressed_refutes)} unsuppressed refute(s)"
    if support_count > 0:
        return ACTIVE, "has supports and all refutes suppressed"
    return WEAKENED, "no supporting evidence attached"


def _conflict_exhausted(key: str, registry: Dict[str, int]) -> bool:
    return registry.get(key, 0) >= MAX_CONFLICT_REEVALS


def _factual_conflicts(
    csg: CognitiveStateGraph,
    snap: GraphSnapshot,
    registry: Dict[str, int],
) -> List[Dict[str, Any]]:
    """Detect Conflict issues caused by unsuppressed refutations."""
    out: List[Dict[str, Any]] = []
    for hid, analysis in snap.per_hypothesis.items():
        if analysis.status == REJECTED:
            continue
        supports = csg.supports_of(hid)
        if not supports:
            continue
        for r in csg.refutes_of(hid):
            if not snap.obs_closure:
                continue
            verdict, _ = _classify_refute(csg, r, supports, snap.obs_closure)
            if verdict != "unsuppressed":
                continue
            key = f"fact:{hid}:{r}"
            if _conflict_exhausted(key, registry):
                continue
            comparable = [s for s in supports if not csg.comparison_settled(s, r)]
            obs = csg.node(r)
            out.append(
                {
                    "kind": "factual",
                    "issue_type": "FACTUAL",
                    "key": key,
                    "hyp_id": hid,
                    "refute_obs_id": r,
                    "refute_id": r,
                    "support_obs_ids": supports,
                    "compare_support_ids": comparable,
                    "segment_id": obs.get("source_slice_id"),
                    "source_slice_id": obs.get("source_slice_id"),
                    "cue_type": obs.get("cue_type"),
                    "reasoning": obs.get("reasoning") or obs.get("semantics", ""),
                }
            )
    return out


def _cycle_conflicts(
    snap: GraphSnapshot,
    registry: Dict[str, int],
) -> List[Dict[str, Any]]:
    """Detect Cycle issues in priority relations."""
    out: List[Dict[str, Any]] = []
    for idx, cycle in enumerate(snap.cycles):
        key = f"cycle:{cycle.get('edge_type', 'dom')}:{idx}"
        if _conflict_exhausted(key, registry):
            continue
        out.append(
            {
                **cycle,
                "kind": "cycle",
                "issue_type": "CYCLE",
                "key": key,
                "cycle_id": key,
            }
        )
    return out


def _resolution_conflicts(
    csg: CognitiveStateGraph,
    snap: GraphSnapshot,
    registry: Dict[str, int],
    *,
    peer_tie_conflicts: Optional[List[Dict[str, Any]]] = None,
) -> List[Dict[str, Any]]:
    """Detect Refine issues for a champion that has no viable child."""
    out: List[Dict[str, Any]] = []
    if not snap.ranking:
        return out
    blocked_peer_keys = {
        str(issue.get("peer_key") or "")
        for issue in (peer_tie_conflicts or [])
        if issue.get("peer_key")
    }
    for peer_key, converged in snap.peer_converged.items():
        if not converged:
            continue
        if peer_key in blocked_peer_keys:
            continue
        group = [
            hid
            for hid in csg.hypotheses()
            if csg.peer_key(hid) == peer_key
            and snap.per_hypothesis.get(hid, HypothesisAnalysis(hid, [], WEAKENED)).status != REJECTED
        ]
        champions = [
            hid
            for hid in group
            if all(
                hid == other or _compare_hypotheses(csg, snap, hid, other) < 0
                for other in group
            )
        ]
        champion = champions[0] if len(champions) == 1 else None
        if not champion:
            continue
        hdata = csg.node(champion)
        geo_path = hdata.get("geo_path") or []
        actual_depth = semantic_depth_from_geo_path(geo_path)
        if actual_depth >= TARGET_DEPTH:
            continue
        active_children = [
            c
            for c in csg.children_of(champion)
            if snap.per_hypothesis.get(c, HypothesisAnalysis(c, [], WEAKENED)).status
            in (ACTIVE, WEAKENED)
        ]
        if active_children:
            continue
        key = f"res:{champion}"
        if _conflict_exhausted(key, registry):
            continue
        if csg.depth_shortfall_accepted(champion):
            continue
        out.append(
            {
                "kind": "resolution",
                "issue_type": "RESOLUTION",
                "key": key,
                "hyp_id": champion,
                "peer_key": peer_key,
                "geo_path": geo_path,
                "actual_depth": actual_depth,
                "target_depth": TARGET_DEPTH,
            }
        )
    return out


def _peer_tie_conflicts(
    csg: CognitiveStateGraph,
    snap: GraphSnapshot,
    *,
    factual_conflicts: Optional[List[Dict[str, Any]]] = None,
    cycle_conflicts: Optional[List[Dict[str, Any]]] = None,
) -> List[Dict[str, Any]]:
    """Detect Tie issues when a peer group lacks a unique champion."""
    out: List[Dict[str, Any]] = []
    factual_by_hyp: Dict[str, List[str]] = {}
    for issue in factual_conflicts or []:
        hyp_id = str(issue.get("hyp_id") or "")
        if hyp_id:
            factual_by_hyp.setdefault(hyp_id, []).append(str(issue.get("key") or ""))
    for peer_key, converged in snap.peer_converged.items():
        if converged:
            continue
        if csg.ambiguity_accepted(peer_key):
            continue
        group = [hid for hid in csg.hypotheses() if csg.peer_key(hid) == peer_key]
        non_rejected = [
            hid for hid in group
            if snap.per_hypothesis.get(hid, HypothesisAnalysis(hid, [], WEAKENED)).status != REJECTED
        ]
        if len(non_rejected) < 2:
            continue
        attached_obs = {
            obs_id
            for hid in non_rejected
            for obs_id in (csg.supports_of(hid) + csg.refutes_of(hid))
        }
        blocking_factual = sorted(
            {
                key
                for hid in non_rejected
                for key in factual_by_hyp.get(hid, [])
            }
        )
        blocking_cycles: List[str] = []
        for issue in cycle_conflicts or []:
            node_ids = {str(x) for x in (issue.get("node_ids") or []) if x}
            if not node_ids:
                continue
            if node_ids & set(non_rejected):
                blocking_cycles.append(str(issue.get("key") or issue.get("cycle_id") or ""))
                continue
            if str(issue.get("node_type") or "").lower() == "observation" and node_ids & attached_obs:
                blocking_cycles.append(str(issue.get("key") or issue.get("cycle_id") or ""))
        if blocking_factual or blocking_cycles:
            continue
        # Collect cue types across group
        all_cues: Set[str] = set()
        per_hyp_cues: Dict[str, Set[str]] = {}
        for hid in non_rejected:
            cues = {
                csg.node(o).get("cue_type") or "other"
                for o in csg.supports_of(hid)
            }
            per_hyp_cues[hid] = cues
            all_cues |= cues
        cue_counts: Dict[str, int] = {}
        for cues in per_hyp_cues.values():
            for cue in cues:
                cue_counts[cue] = cue_counts.get(cue, 0) + 1
        required_cues = set(DEFAULT_DISAMBIGUATION_CUES) | all_cues
        cue_priority = {cue: idx for idx, cue in enumerate(DEFAULT_DISAMBIGUATION_CUES)}
        missing = sorted(
            [cue for cue in required_cues if cue_counts.get(cue, 0) < len(non_rejected)],
            key=lambda cue: (
                0 if cue_counts.get(cue, 0) > 0 else 1,
                cue_counts.get(cue, 0),
                cue_priority.get(cue, len(cue_priority)),
                cue,
            ),
        )
        out.append(
            {
                "kind": "peer_tie",
                "issue_type": "PEER_TIE",
                "key": f"tie:{peer_key}",
                "peer_key": peer_key,
                "hyp_ids": non_rejected,
                "missing_cue_types": missing[:3],
                "attached_obs_ids": sorted(attached_obs),
            }
        )
    return out


def _compare_hypotheses(csg: CognitiveStateGraph, snap: GraphSnapshot, h1: str, h2: str) -> int:
    """Compare two peer hypotheses under the current partial order."""
    # Rejected candidates lose to any non-rejected peer.
    r1 = snap.per_hypothesis[h1].status == REJECTED
    r2 = snap.per_hypothesis[h2].status == REJECTED
    if r1 != r2:
        return 1 if r1 else -1

    # Compare using explicit and observation-induced hypothesis priority only.
    h1_over_h2 = _hyp_reaches(snap, h1, h2)
    h2_over_h1 = _hyp_reaches(snap, h2, h1)
    if h1_over_h2 and not h2_over_h1:
        return -1
    if h2_over_h1 and not h1_over_h2:
        return 1

    # Otherwise the peer group remains unresolved and should surface as a Tie.
    return 0


def _compute_peer_converged(csg: CognitiveStateGraph, snap: GraphSnapshot) -> Dict[str, bool]:
    """Return whether each peer group has exactly one active champion."""
    peer_keys = {csg.peer_key(h) for h in csg.hypotheses()}
    result: Dict[str, bool] = {}
    for pk in peer_keys:
        group = [hid for hid in csg.hypotheses() if csg.peer_key(hid) == pk]
        if not group:
            result[pk] = True
            continue
        active_group = [
            hid
            for hid in group
            if snap.per_hypothesis.get(hid, HypothesisAnalysis(hid, [], WEAKENED)).status != REJECTED
        ]
        if len(active_group) < 2:
            result[pk] = True
            continue
        champions = []
        for candidate in active_group:
            if all(
                candidate == other or _compare_hypotheses(csg, snap, candidate, other) < 0
                for other in active_group
            ):
                champions.append(candidate)
        if len(champions) != 1:
            result[pk] = False
            continue
        result[pk] = True
    return result


def _annotate_dominated_hypotheses(csg: CognitiveStateGraph, snap: GraphSnapshot) -> None:
    """Expose dominated-peer annotations on hypothesis nodes for audit output."""
    per_hyp = snap.per_hypothesis
    for analysis in per_hyp.values():
        analysis.is_dominated = False
        analysis.dominated_by = []

    for _, group in csg.active_peer_groups().items():
        if len(group) < 2:
            continue
        active_group = [
            hid for hid in group
            if per_hyp.get(hid, HypothesisAnalysis(hid, [], WEAKENED)).status != REJECTED
        ]
        if len(active_group) < 2:
            continue
        for hid in active_group:
            dominators = [
                other
                for other in active_group
                if other != hid
                and _hyp_reaches(snap, other, hid)
                and not _hyp_reaches(snap, hid, other)
            ]
            analysis = per_hyp.get(hid)
            if not analysis:
                continue
            analysis.is_dominated = bool(dominators)
            analysis.dominated_by = sorted(dominators)


def _convergence(snap: GraphSnapshot) -> tuple[bool, str]:
    """Evaluate the deterministic stopping condition for Algorithm 1."""
    if not snap.per_hypothesis:
        return False, ""
    top = snap.top()
    if top is None:
        return False, ""
    top_a = snap.per_hypothesis[top]
    if _hyp_id_is_fallback(top, {"geo_path": top_a.geo_path}):
        return False, ""
    if not _geo_path_actionable(top_a.geo_path):
        return False, ""
    if snap.open_conflicts:
        return False, ""
    if top_a.status != ACTIVE or not top_a.all_refutes_suppressed:
        return False, ""
    if snap.closure_delta != 0:
        return False, ""
    if snap.champion_changed:
        return False, ""
    if snap.phi_delta >= PHI_EPSILON:
        return False, ""
    return (
        True,
        "converged: no open conflicts, closure stable, champion stable, phi_delta < epsilon",
    )


def _graph_signature(csg: CognitiveStateGraph) -> tuple:
    """Compact, order-independent fingerprint of the graph's active topology.

    Two equal signatures mean the graph has not gained/lost any node or active
    edge of a given type since the previous round -- i.e. no worker made
    durable progress.  Tombstoned (audit-removed) edges are excluded so that
    re-projecting already-blocked ops does not count as change.
    """
    counts = {"SUPPORTS": 0, "REFUTES": 0, "DOMINATES": 0}
    for _, _, d in csg.iter_edges(data=True):
        etype = d.get("etype")
        if etype in counts:
            counts[etype] += 1
    return (
        csg.g.number_of_nodes(),
        len(csg.hypotheses()),
        counts["SUPPORTS"],
        counts["REFUTES"],
        counts["DOMINATES"],
    )


def analyze(
    csg: CognitiveStateGraph,
    conflict_registry: Optional[Dict[str, int]] = None,
) -> GraphSnapshot:
    """Run the full deterministic CSG analysis pass.

    Paper mapping:
      - Sec. 3.3: recompute status and open issues after each graph update.
      - Algorithm 1: Diagnose returns the current blocking issues before the
        next dispatch.

    The returned snapshot is read-only from the scheduler's perspective.
    """
    registry = conflict_registry if conflict_registry is not None else {}
    snap = GraphSnapshot(round=csg.current_round)
    # Stagnation tracking counts consecutive rounds with unchanged active graph
    # topology. The planner can then stop repeated dispatches that add no CSG
    # evidence.
    signature = _graph_signature(csg)
    prev_signature = getattr(csg, "_prev_graph_signature", None)
    if prev_signature is not None and signature == prev_signature:
        csg._stagnation_count = int(getattr(csg, "_stagnation_count", 0)) + 1
    else:
        csg._stagnation_count = 0
    csg._prev_graph_signature = signature
    snap.stagnation_count = csg._stagnation_count

    snap.obs_closure, snap.hyp_closure = build_all_closures(csg)
    snap.cycles = list(snap.obs_closure.cycles) + list(snap.hyp_closure.cycles)
    closure_pairs = {
        (DOM_OBS, u, v)
        for u, targets in snap.obs_closure.reachable.items()
        for v in targets
    } | {
        (DOM_HYP, u, v)
        for u, targets in snap.hyp_closure.reachable.items()
        for v in targets
    }
    prev_closure_pairs = getattr(csg, "_prev_closure_pairs", set()) or set()
    snap.closure_delta = len(closure_pairs - prev_closure_pairs)
    csg._prev_closure_pairs = set(closure_pairs)

    for hid in csg.hypotheses():
        hdata = csg.node(hid)
        supports = csg.supports_of(hid)
        eff_supports = effective_supports(csg, hid)
        refutes = csg.refutes_of(hid)

        unsuppressed: List[str] = []
        suppressed: List[Dict[str, Any]] = []
        has_overriding = False

        for r in refutes:
            verdict, other = _classify_refute(csg, r, supports, snap.obs_closure)
            if verdict == "suppressed":
                suppressed.append(
                    {
                        "refute_id": r,
                        "refute_obs_id": r,
                        "dominated_by": other,
                        "reasoning": csg.node(other).get("reasoning", "") if other else "",
                    }
                )
            elif verdict == "overriding":
                unsuppressed.append(r)
                has_overriding = True
            else:
                unsuppressed.append(r)

        coverage = sorted({csg.node(s).get("cue_type", "other") for s in eff_supports})
        asserted = str(hdata.get("asserted_status", "") or "").upper()
        hard_excluded = asserted in (REJECTED, "EXCLUDED")
        status, reason = _derive_status(
            hard_excluded=hard_excluded,
            support_count=len(supports),
            unsuppressed_refutes=unsuppressed,
            has_overriding_refute=has_overriding,
        )

        analysis = HypothesisAnalysis(
            hyp_id=hid,
            geo_path=hdata.get("geo_path", []),
            status=status,
            status_reason=reason,
            support_count=len(supports),
            effective_support_count=len(eff_supports),
            unsuppressed_refutes=unsuppressed,
            suppressed_refutes=suppressed,
            cue_type_coverage=coverage,
        )
        snap.per_hypothesis[hid] = analysis
        csg.g.nodes[hid]["status"] = status
        csg.g.nodes[hid]["status_reason"] = reason

    _build_inferred_hyp_dominance(csg, snap)
    _build_combined_hyp_reachability(csg, snap)
    snap.ranking = sorted(
        snap.per_hypothesis.keys(),
        key=cmp_to_key(lambda a, b: _compare_hypotheses(csg, snap, a, b)),
    )
    previous_top = getattr(csg, "_prev_champion", None)
    current_top = snap.top()
    snap.champion_changed = previous_top is not None and current_top != previous_top
    csg._prev_champion = current_top
    snap.peer_converged = _compute_peer_converged(csg, snap)
    _annotate_dominated_hypotheses(csg, snap)
    for hid, analysis in snap.per_hypothesis.items():
        csg.g.nodes[hid]["is_dominated"] = analysis.is_dominated
        csg.g.nodes[hid]["dominated_by"] = list(analysis.dominated_by)

    snap.open_conflicts = []
    factual = _factual_conflicts(csg, snap, registry)
    snap.open_conflicts.extend(factual)
    cycles = _cycle_conflicts(snap, registry)
    snap.open_conflicts.extend(cycles)
    peer_ties = _peer_tie_conflicts(
        csg,
        snap,
        factual_conflicts=factual,
        cycle_conflicts=cycles,
    )
    snap.open_conflicts.extend(peer_ties)
    snap.open_conflicts.extend(
        _resolution_conflicts(
            csg,
            snap,
            registry,
            peer_tie_conflicts=peer_ties,
        )
    )
    snap.open_issues = list(snap.open_conflicts)

    # Auxiliary competition/explanation scores support action selection. They
    # do not replace the paper's Cycle/Conflict/Tie/Refine issue priority.
    per_hyp_dict = {k: asdict(v) for k, v in snap.per_hypothesis.items()}
    snap.competition_pairs = derive_competition_pairs(csg)
    potentials = compute_potentials(csg, per_hyp_dict)
    potentials = ced_update(potentials, snap.competition_pairs)
    prev_phi = getattr(csg, "_prev_phi", None) or {}
    snap.phi_delta = l_inf_norm(potentials, prev_phi)
    csg._prev_phi = dict(potentials)
    write_potentials_to_hypotheses(csg, potentials)
    snap.stable_explanation_set = stable_explanation_set(potentials, per_hyp_dict)
    snap.disc_gap = compute_disc_gap(csg, snap.peer_converged)
    snap.action_values = value_actions(csg, potentials, snap.disc_gap)
    for hid, analysis in snap.per_hypothesis.items():
        analysis.phi = potentials.get(hid, 0.0)

    snap.should_stop, snap.stop_reason = _convergence(snap)
    return snap
