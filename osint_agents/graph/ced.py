"""
Auxiliary competition and explanation scores derived from CSG topology.

This module derives competition pairs, explanation potentials, a stable
candidate set, and action values. It makes no LLM calls.

Paper scope note:
  - Sec. 3.3 defines the open-issue diagnostics and champion condition.
  - These scores are implementation-level scheduling aids computed after the
    formal Cycle/Conflict/Tie/Refine diagnostics.
  - They do not replace the graph update Phi, the issue priority, or the
    formal champion definition.
"""

from __future__ import annotations

import os
from typing import Any, Dict, List, Optional, Set, Tuple

from osint_agents.graph.csg import CognitiveStateGraph, REJECTED
from osint_agents.utils.geo_hierarchy import semantic_depth_from_geo_path

LAMBDA = float(os.environ.get("OSINT_CED_LAMBDA", "0.3"))
TAU = float(os.environ.get("OSINT_CED_TAU", "0.1"))
PHI_EPSILON = float(os.environ.get("OSINT_PHI_EPSILON", "0.05"))

_CUE_WEIGHTS = {
    "license_plate": 3.0,
    "text_sign": 2.5,
    "map_result": 2.5,
    "geo_anchor": 2.0,
    "architecture": 1.5,
    "vegetation": 1.0,
    "region_scope": 0.8,
    "other": 0.5,
}


def _cue_weight(cue_type: str) -> float:
    return _CUE_WEIGHTS.get((cue_type or "other").lower(), 0.5)


def derive_competition_pairs(csg: CognitiveStateGraph) -> List[Dict[str, Any]]:
    """Derive candidate pairs that may benefit from additional discrimination."""
    pairs: List[Dict[str, Any]] = []
    seen: Set[Tuple[str, str]] = set()
    hyps = [h for h in csg.hypotheses() if csg.node(h).get("status") != REJECTED]

    for i, hi in enumerate(hyps):
        for hj in hyps[i + 1 :]:
            key = tuple(sorted((hi, hj)))
            if key in seen:
                continue
            shared = set(csg.supports_of(hi)) & set(csg.supports_of(hj))
            same_peer = csg.peer_key(hi) == csg.peer_key(hj)
            if not shared and not same_peer:
                continue
            seen.add(key)
            pairs.append(
                {
                    "hyp_i": hi,
                    "hyp_j": hj,
                    "c_ij": len(shared) + (1 if same_peer else 0),
                    "shared_obs": sorted(shared),
                }
            )
    return pairs


def compute_potentials(
    csg: CognitiveStateGraph,
    per_hyp: Dict[str, Any],
) -> Dict[str, float]:
    """Compute a heuristic potential from supports, refutations, and cue mix."""
    phi: Dict[str, float] = {}
    for hid in csg.hypotheses():
        h = csg.node(hid)
        if h.get("status") == REJECTED:
            phi[hid] = 0.0
            continue
        supports = csg.supports_of(hid)
        refutes = csg.refutes_of(hid)
        analysis = per_hyp.get(hid, {})
        unsup = len(analysis.get("unsuppressed_refutes") or [])
        cue_score = sum(_cue_weight(csg.node(o).get("cue_type", "other")) for o in supports)
        depth_bonus = semantic_depth_from_geo_path(h.get("geo_path") or []) * 0.2
        phi[hid] = max(0.0, cue_score + depth_bonus - unsup * 1.5 - len(refutes) * 0.5)
    return phi


def ced_update(
    potentials: Dict[str, float],
    competition: List[Dict[str, Any]],
    lam: float = LAMBDA,
) -> Dict[str, float]:
    """Apply a small pairwise competition penalty to heuristic potentials."""
    out = dict(potentials)
    for _ in range(2):
        nxt = dict(out)
        for pair in competition:
            hi, hj = pair["hyp_i"], pair["hyp_j"]
            cij = float(pair.get("c_ij", 1))
            if out.get(hi, 0) < out.get(hj, 0):
                nxt[hi] = out.get(hi, 0) - lam * cij * (out.get(hj, 0) - out.get(hi, 0))
            if out.get(hj, 0) < out.get(hi, 0):
                nxt[hj] = out.get(hj, 0) - lam * cij * (out.get(hi, 0) - out.get(hj, 0))
        out = nxt
    return out


def stable_explanation_set(
    potentials: Dict[str, float],
    per_hyp: Dict[str, Any],
    tau: float = TAU,
) -> List[str]:
    """Return non-rejected hypotheses whose potential exceeds tau."""
    out = []
    for hid, phi in potentials.items():
        if phi < tau:
            continue
        st = (per_hyp.get(hid) or {}).get("status", "")
        if st == REJECTED:
            continue
        out.append(hid)
    if not out and potentials:
        top = max(potentials, key=potentials.get)
        if potentials[top] > 0:
            out = [top]
    return sorted(out, key=lambda h: -potentials.get(h, 0))


def compute_disc_gap(
    csg: CognitiveStateGraph,
    peer_converged: Dict[str, bool],
) -> List[Dict[str, Any]]:
    """Suggest cue types that could split a non-converged peer group."""
    gaps: List[Dict[str, Any]] = []
    candidate_cues = ["license_plate", "text_sign", "vegetation", "architecture"]
    for pk, converged in peer_converged.items():
        if converged:
            continue
        group = [h for h in csg.hypotheses() if csg.peer_key(h) == pk]
        if len(group) < 2:
            continue
        group_cues: Set[str] = set()
        for hid in group:
            for o in csg.supports_of(hid):
                group_cues.add(csg.node(o).get("cue_type") or "other")
        missing = [c for c in candidate_cues if c not in group_cues]
        if not missing:
            missing = ["license_plate"]
        best_slice = _best_slice_for_group(csg)
        gaps.append(
            {
                "cue_type": missing[0],
                "peer_key": pk,
                "best_slice_id": best_slice,
                "missing_cue_types": missing[:3],
            }
        )
    return gaps


def _best_slice_for_group(csg: CognitiveStateGraph) -> Optional[str]:
    slices = [s for s in csg.nodes_of("Slice") if s != "__geo_bootstrap__"]
    if not slices:
        return None
    return sorted(slices, key=lambda s: len(csg.node(s).get("applied_tools") or []))[0]


def value_actions(
    csg: CognitiveStateGraph,
    potentials: Dict[str, float],
    disc_gap: List[Dict[str, Any]],
) -> List[Dict[str, Any]]:
    """Estimate heuristic values for slice-exploration actions."""
    actions: List[Dict[str, Any]] = []
    for gap in disc_gap:
        sid = gap.get("best_slice_id")
        if not sid:
            continue
        actions.append(
            {
                "slice_ids": [sid],
                "intent": gap.get("cue_type", "license_plate"),
                "value": 2.0,
                "peer_key": gap.get("peer_key", ""),
            }
        )
    for sid in csg.nodes_of("Slice"):
        if sid == "__geo_bootstrap__":
            continue
        tools = csg.node(sid).get("applied_tools") or []
        if len(tools) >= 3:
            continue
        actions.append(
            {
                "slice_ids": [sid],
                "intent": "explore",
                "value": 0.5 + 0.1 * (3 - len(tools)),
                "peer_key": "",
            }
        )
    actions.sort(key=lambda a: -a.get("value", 0))
    return actions[:5]


def l_inf_norm(
    potentials: Dict[str, float],
    prev: Optional[Dict[str, float]],
) -> float:
    """Return the maximum absolute change in potential values."""
    if not prev:
        return float("inf")
    keys = set(potentials) | set(prev)
    return max(abs(potentials.get(k, 0) - prev.get(k, 0)) for k in keys) if keys else 0.0


def write_potentials_to_hypotheses(csg: CognitiveStateGraph, potentials: Dict[str, float]) -> None:
    """Expose auxiliary potential values on hypothesis nodes for tracing."""
    for hid, phi in potentials.items():
        if csg.has_node(hid):
            csg.g.nodes[hid]["explanation_potential"] = phi
