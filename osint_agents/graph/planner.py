"""
Open-issue-driven planner for one bounded GeoVerdict dispatch.

Pure deterministic logic; no LLM calls are made here. The planner maps the
current GraphSnapshot to at most one PendingAction for the next round.

Paper mapping:
  - Sec. 3.3 and Algorithm 1: legal-action construction.
  - ``plan`` applies the paper's Cycle > Conflict > Tie > Refine priority and
    returns a bounded PendingAction; it never lets a worker invent an
    out-of-repertoire control transition.
  - The issue registry is the concrete budget/exhaustion mechanism used before
    a residual ambiguity or depth shortfall may be accepted.
"""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from typing import Dict, List, Literal, Optional, Tuple

from osint_agents.graph.csg import CognitiveStateGraph
from osint_agents.graph.engine import GraphSnapshot, MAX_ISSUE_REEVALS
from osint_agents.graph.ced import PHI_EPSILON

MAX_SLICE_TOOLS = 3
GEO_BOOTSTRAP_SLICE_ID = "__geo_bootstrap__"
PLANNER_EXHAUSTED_CAPABILITY = "exhausted"
# Consecutive no-change rounds after which the planner stops aimless slice
# exploration and forces a geo_synthesis refinement attempt.
STAGNATION_FORCE_GEO_SYNTHESIS_ROUNDS = int(
    os.environ.get("OSINT_STAGNATION_ROUNDS", "3")
)


def _is_non_bootstrap_observation(csg: CognitiveStateGraph, obs_id: str) -> bool:
    source_slice_id = str(csg.node(obs_id).get("source_slice_id") or "").strip()
    return bool(source_slice_id) and source_slice_id != GEO_BOOTSTRAP_SLICE_ID


def _attached_candidate_observations(
    csg: CognitiveStateGraph,
    hyp_ids: List[str],
) -> List[str]:
    attached: List[str] = []
    seen = set()
    for hyp_id in hyp_ids:
        for obs_id in csg.supports_of(hyp_id) + csg.refutes_of(hyp_id):
            if obs_id in seen:
                continue
            seen.add(obs_id)
            attached.append(obs_id)
    return attached


def _refinement_anchor_obs_ids(
    csg: CognitiveStateGraph,
    hyp_id: str,
) -> List[str]:
    anchors: List[str] = []
    seen = set()
    for obs_id in csg.supports_of(hyp_id) + csg.refutes_of(hyp_id):
        if obs_id in seen:
            continue
        seen.add(obs_id)
        if not _is_non_bootstrap_observation(csg, obs_id):
            continue
        anchors.append(obs_id)
    return anchors


def _slice_targets_for_hypothesis(
    csg: CognitiveStateGraph,
    hyp_id: str,
) -> List[str]:
    slice_ids: List[str] = []
    seen = set()
    for obs_id in _refinement_anchor_obs_ids(csg, hyp_id):
        slice_id = str(csg.node(obs_id).get("source_slice_id") or "").strip()
        if not slice_id or slice_id in seen:
            continue
        seen.add(slice_id)
        slice_ids.append(slice_id)
    if slice_ids:
        return slice_ids
    fallback = [sid for sid in csg.nodes_of("Slice") if sid != GEO_BOOTSTRAP_SLICE_ID]
    return sorted(fallback)


def _peer_tie_should_synthesize(
    csg: CognitiveStateGraph,
    issue: Dict,
) -> bool:
    hyp_ids = [str(h) for h in (issue.get("hyp_ids") or []) if h]
    if not hyp_ids:
        return False
    attached_obs_ids = _attached_candidate_observations(csg, hyp_ids)
    if any(_is_non_bootstrap_observation(csg, oid) for oid in attached_obs_ids):
        return False
    obs_ids = [
        oid
        for oid in csg.observations()
        if _is_non_bootstrap_observation(csg, oid)
    ]
    return bool(obs_ids)


def _intent_tokens(intent: str) -> List[str]:
    key = str(intent or "").strip().lower()
    mapping = {
        "license_plate": [
            "vehicle",
            "car",
            "bus",
            "taxi",
            "truck",
            "scooter",
            "motor",
            "plate",
            "bike",
            "parking",
        ],
        "text_sign": [
            "sign",
            "signage",
            "text",
            "shop",
            "store",
            "brand",
            "logo",
            "banner",
        ],
        "road_sign": [
            "road",
            "street",
            "lane",
            "crosswalk",
            "traffic",
            "pavement",
            "marking",
            "intersection",
        ],
    }
    if key in mapping:
        return mapping[key]
    return [part for part in key.replace("-", "_").split("_") if part]


def _slice_observation_ids(csg: CognitiveStateGraph, slice_id: str) -> List[str]:
    return [
        oid
        for oid in csg.observations()
        if str(csg.node(oid).get("source_slice_id") or "").strip() == str(slice_id)
    ]


def _slice_observation_count(csg: CognitiveStateGraph, slice_id: str) -> int:
    return len(_slice_observation_ids(csg, slice_id))


def _slice_has_intent_attempt(csg: CognitiveStateGraph, slice_id: str, intent: str) -> bool:
    applied_tools = [str(x) for x in (csg.node(slice_id).get("applied_tools") or []) if x]
    return f"intent:{intent}" in applied_tools


# Number of tool invocations this slice has received that produced zero observations.
# Used to detect "tried N times, yielded nothing" slices and deprioritise them
# faster than the raw applied_tools count alone would.
ZERO_YIELD_PENALTY_PER_ATTEMPT = 4   # score penalty per failed attempt
ZERO_YIELD_GIVEUP_THRESHOLD = 2      # attempts before a zero-yield slice leaves the priority pool


def _slice_zero_yield_attempts(csg: CognitiveStateGraph, slice_id: str) -> int:
    """Return the number of tool applications this slice received that did not
    produce any observations.  A slice with obs_count > 0 always returns 0."""
    if _slice_observation_count(csg, slice_id) > 0:
        return 0
    return len([x for x in (csg.node(slice_id).get("applied_tools") or []) if x])


def _slice_relevance_score(
    csg: CognitiveStateGraph,
    slice_id: str,
    *,
    intent: str,
    missing: List[str],
) -> int:
    node = csg.node(slice_id)
    keyword = str(node.get("keyword") or "").strip().lower()
    obs_ids = _slice_observation_ids(csg, slice_id)
    obs_count = len(obs_ids)
    applied_tools = [str(x) for x in (node.get("applied_tools") or []) if x]
    score = 0

    if obs_count == 0:
        # Untried slice: high priority.  Each failed attempt (tool applied but
        # 0 observations produced) progressively reduces priority so the planner
        # stops revisiting barren slices and looks elsewhere sooner.
        zero_attempts = len(applied_tools)
        score += 6 - (zero_attempts * ZERO_YIELD_PENALTY_PER_ATTEMPT)
    elif obs_count <= 2:
        score += 2
    else:
        score -= min(obs_count, 4)

    text_blob_parts = [keyword]
    for oid in obs_ids[:8]:
        obs_node = csg.node(oid)
        text_blob_parts.extend(
            [
                str(obs_node.get("cue_type") or "").strip().lower(),
                str(obs_node.get("semantics") or "").strip().lower(),
            ]
        )
    text_blob = " ".join(part for part in text_blob_parts if part)

    for cue in [intent] + list(missing):
        for token in _intent_tokens(cue):
            if token and token in text_blob:
                score += 3 if cue == intent else 1

    if f"intent:{intent}" not in applied_tools:
        score += 4
    else:
        score -= 3
    if "slice_analysis" not in applied_tools:
        score += 1
    score -= len(applied_tools)
    return score


def _slice_candidates_for_peer_tie(
    csg: CognitiveStateGraph,
    *,
    intent: str,
) -> List[str]:
    slices = [s for s in csg.nodes_of("Slice") if s != "__geo_bootstrap__"]
    if not slices:
        return []
    fresh_for_intent = [
        sid for sid in slices if not _slice_has_intent_attempt(csg, sid, intent)
    ]
    candidate_pool = fresh_for_intent or slices
    zero_obs = [sid for sid in candidate_pool if _slice_observation_count(csg, sid) == 0]
    # Split zero-obs slices into "fresh" (haven't hit the giveup threshold) and
    # "stale" (tried multiple times but yielded nothing).  Prefer fresh over
    # stale; only fall back to stale when nothing better is available.
    fresh_zero_obs = [
        sid for sid in zero_obs
        if _slice_zero_yield_attempts(csg, sid) < ZERO_YIELD_GIVEUP_THRESHOLD
    ]
    stale_zero_obs = [
        sid for sid in zero_obs
        if _slice_zero_yield_attempts(csg, sid) >= ZERO_YIELD_GIVEUP_THRESHOLD
    ]
    if fresh_zero_obs:
        return fresh_zero_obs
    if candidate_pool and not stale_zero_obs:
        # All zero-obs slices are stale; prefer slices that have yielded something
        return candidate_pool
    # Last resort: include stale zero-obs slices so the planner can still surface
    # them to the exhaustion check rather than hiding them.
    return stale_zero_obs or candidate_pool


def _slice_peer_tie_score(
    csg: CognitiveStateGraph,
    slice_id: str,
    *,
    intent: str,
    missing: List[str],
) -> int:
    return _slice_relevance_score(csg, slice_id, intent=intent, missing=missing)


@dataclass
class PendingAction:
    """One legal action selected for the next reasoning round.

    Paper mapping:
      - Sec. 3.3: the deterministic routine enumerates bounded actions for
        the current highest-priority open issue.
    """

    capability: Literal["execute", "generate", "criticize", "finalize", "exhausted"]
    slice_ids: List[str] = field(default_factory=list)
    target_hyp_ids: List[str] = field(default_factory=list)
    related_issue_keys: List[str] = field(default_factory=list)
    mode: str = ""
    parent_hyp_id: Optional[str] = None
    criticize_pairs: List[Tuple[str, str]] = field(default_factory=list)
    cycle_id: Optional[str] = None
    peer_key: Optional[str] = None
    intent: str = ""
    phase: str = ""
    success_criteria: str = ""
    triggered_by: str = ""
    missing_cue_types: List[str] = field(default_factory=list)
    action_value: Optional[float] = None

    def to_dict(self) -> dict:
        return {
            "capability": self.capability,
            "slice_ids": self.slice_ids,
            "target_hyp_ids": self.target_hyp_ids,
            "related_issue_keys": self.related_issue_keys,
            "mode": self.mode,
            "parent_hyp_id": self.parent_hyp_id,
            "criticize_pairs": list(self.criticize_pairs),
            "cycle_id": self.cycle_id,
            "peer_key": self.peer_key,
            "intent": self.intent,
            "phase": self.phase,
            "success_criteria": self.success_criteria,
            "triggered_by": self.triggered_by,
            "missing_cue_types": self.missing_cue_types,
            "action_value": self.action_value,
        }


def _registry_exhausted(key: str, registry: Dict[str, int]) -> bool:
    return registry.get(key, 0) >= MAX_ISSUE_REEVALS


def _plan_factual(
    csg: CognitiveStateGraph,
    issue: Dict,
    registry: Dict[str, int],
) -> Optional[PendingAction]:
    """Plan a Conflict action for an unsuppressed refutation."""
    key = issue.get("key") or ""
    if _registry_exhausted(key, registry):
        return None
    hyp_id = issue.get("hyp_id", "")
    refute_id = issue.get("refute_obs_id") or issue.get("refute_id", "")
    comparable = issue.get("compare_support_ids") or issue.get("support_obs_ids") or []
    pairs = [(s, refute_id) for s in comparable if not csg.comparison_settled(s, refute_id)]
    if pairs:
        return PendingAction(
            capability="criticize",
            criticize_pairs=pairs,
            triggered_by=key,
            intent="domination_ruling",
        )
    slice_id = issue.get("source_slice_id") or issue.get("segment_id")
    if slice_id:
        return PendingAction(
            capability="execute",
            slice_ids=[str(slice_id)],
            intent=issue.get("cue_type") or "explore",
            triggered_by=key,
        )
    return None


def _plan_resolution(
    csg: CognitiveStateGraph,
    issue: Dict,
    registry: Dict[str, int],
) -> Optional[PendingAction]:
    """Plan a Refine action for a champion below the target depth."""
    key = issue.get("key") or ""
    if _registry_exhausted(key, registry):
        return None
    hyp_id = issue.get("hyp_id")
    if not hyp_id:
        return None
    hyp_id = str(hyp_id)
    anchors = _refinement_anchor_obs_ids(csg, hyp_id)
    if anchors:
        return PendingAction(
            capability="generate",
            mode="refine",
            parent_hyp_id=hyp_id,
            target_hyp_ids=[hyp_id],
            intent="synthesize_existing_observations",
            phase="ground_candidates",
            success_criteria=f"refine {hyp_id} only from already attached observation evidence",
            triggered_by=key,
        )
    return PendingAction(
        capability="execute",
        slice_ids=_slice_targets_for_hypothesis(csg, hyp_id)[:2],
        target_hyp_ids=[hyp_id],
        intent="geo_anchor",
        phase="ground_candidates",
        success_criteria=f"collect observation evidence that can justify child hypotheses under {hyp_id}",
        triggered_by=key,
    )


def _plan_cycle(issue: Dict, registry: Dict[str, int]) -> Optional[PendingAction]:
    """Plan the Critic action used to repair a priority cycle."""
    key = issue.get("key") or ""
    if _registry_exhausted(key, registry):
        return None
    return PendingAction(
        capability="criticize",
        cycle_id=str(issue.get("cycle_id") or key),
        intent="resolve_cycle",
        triggered_by=key,
    )


def _plan_peer_tie(csg: CognitiveStateGraph, issue: Dict) -> Optional[PendingAction]:
    """Plan evidence gathering or synthesis for a Tie issue."""
    key = issue.get("key", "")
    if _peer_tie_should_synthesize(csg, issue):
        return PendingAction(
            capability="generate",
            mode="refine",
            intent="synthesize_existing_observations",
            triggered_by=key,
        )
    missing = list(issue.get("missing_cue_types") or [])
    intent = missing[0] if missing else "explore"
    slices = _slice_candidates_for_peer_tie(csg, intent=intent)
    if not slices:
        return None

    def tool_count(sid: str) -> int:
        return len(csg.node(sid).get("applied_tools") or [])

    target = sorted(
        slices,
        key=lambda sid: (
            -_slice_peer_tie_score(csg, sid, intent=intent, missing=missing),
            tool_count(sid),
            sid,
        ),
    )[0]
    return PendingAction(
        capability="execute",
        slice_ids=[target],
        intent=intent,
        missing_cue_types=missing,
        triggered_by=key,
    )


def _plan_action_values(snap: GraphSnapshot) -> Optional[PendingAction]:
    """Fallback to auxiliary action values when no formal issue action fires."""
    if snap.phi_delta < PHI_EPSILON:
        return None
    if not snap.action_values:
        return None
    top = snap.action_values[0]
    return PendingAction(
        capability="execute",
        slice_ids=list(top.get("slice_ids") or []),
        intent=str(top.get("intent") or "explore"),
        action_value=float(top.get("value") or 0),
        triggered_by="ced:action_values",
    )


def _plan_disc_gap(snap: GraphSnapshot, csg: CognitiveStateGraph) -> Optional[PendingAction]:
    """Fallback to an auxiliary discriminative cue gap."""
    if not snap.disc_gap:
        return None
    gap = snap.disc_gap[0]
    sid = gap.get("best_slice_id")
    if not sid:
        return None
    missing = list(gap.get("missing_cue_types") or [gap.get("cue_type", "explore")])
    return PendingAction(
        capability="execute",
        slice_ids=[str(sid)],
        intent=str(gap.get("cue_type") or missing[0]),
        missing_cue_types=missing,
        triggered_by=f"dea:{gap.get('peer_key', '')}",
    )


def _plan_explore(csg: CognitiveStateGraph) -> Optional[PendingAction]:
    """Select a bounded exploratory slice action when issues provide no target."""
    slices = _slice_candidates_for_peer_tie(csg, intent="explore")
    if not slices:
        return None
    ranked = sorted(
        slices,
        key=lambda sid: (
            -_slice_relevance_score(csg, sid, intent="explore", missing=[]),
            len(csg.node(sid).get("applied_tools") or []),
            sid,
        ),
    )
    for sid in ranked:
        tools = csg.node(sid).get("applied_tools") or []
        if len(tools) < MAX_SLICE_TOOLS:
            return PendingAction(
                capability="execute",
                slice_ids=[sid],
                intent="explore",
            )
    return None


def plan(
    csg: CognitiveStateGraph,
    snap: GraphSnapshot,
    issue_registry: Optional[Dict[str, int]] = None,
) -> Optional[PendingAction]:
    """Select one PendingAction by open-issue priority and bounded fallbacks.

    Paper mapping:
      - Sec. 3.3 and Algorithm 1: diagnose issues, select the highest-priority
        executable action, then dispatch a bounded worker task.

    Returns a ``PendingAction`` with ``capability=PLANNER_EXHAUSTED_CAPABILITY``
    when all issue-driven and exploration paths are exhausted but open issues
    remain, signalling a deadlock (information exhausted, not converged).
    Returns ``None`` only when there are genuinely no issues and no exploration
    candidates at all (unexpected edge case).
    """
    registry = issue_registry if issue_registry is not None else {}

    if snap.should_stop:
        return PendingAction(capability="finalize", triggered_by="engine:should_stop")

    factual = [c for c in snap.open_issues if c.get("kind") == "factual"]
    for issue in factual:
        action = _plan_factual(csg, issue, registry)
        if action:
            return action

    cycles = [c for c in snap.open_issues if c.get("kind") == "cycle"]
    for issue in cycles:
        action = _plan_cycle(issue, registry)
        if action:
            return action

    if not csg.hypotheses():
        return PendingAction(capability="generate", mode="initial")

    for issue in [c for c in snap.open_issues if c.get("kind") == "peer_tie"]:
        action = _plan_peer_tie(csg, issue)
        if action:
            return action

    resolution = [c for c in snap.open_issues if c.get("kind") == "resolution"]
    for issue in resolution:
        action = _plan_resolution(csg, issue, registry)
        if action:
            return action

    av = _plan_action_values(snap)
    if av:
        return av

    for peer_key, converged in snap.peer_converged.items():
        if not converged:
            group = [h for h in csg.hypotheses() if csg.peer_key(h) == peer_key]
            if len(group) >= 2:
                action = _plan_peer_tie(
                    csg,
                    {
                        "key": f"tie:{peer_key}",
                        "missing_cue_types": ["explore"],
                    },
                )
                if action:
                    return action

    dg = _plan_disc_gap(snap, csg)
    if dg:
        return dg

    # Repeated dispatches that add no active graph evidence are bounded. The
    # planner then asks Geo synthesis to refine from the current graph instead
    # of repeatedly exploring the same slice state.
    if (
        getattr(snap, "stagnation_count", 0) >= STAGNATION_FORCE_GEO_SYNTHESIS_ROUNDS
        and csg.hypotheses()
    ):
        return PendingAction(
            capability="generate",
            mode="refine",
            triggered_by="planner:stagnation",
            intent=f"force geo_synthesis after {snap.stagnation_count} no-change rounds",
        )

    explore = _plan_explore(csg)
    if explore:
        return explore

    # All issue-driven and exploration paths returned None.
    # If there are still open issues this is a deadlock: the planner has no
    # actionable path but the graph has not converged.  Signal this explicitly
    # so callers can surface a meaningful stop reason to the agent.
    if snap.open_issues:
        exhausted_issue_kinds = sorted(
            {str(c.get("kind") or c.get("issue_type") or "unknown") for c in snap.open_issues}
        )
        return PendingAction(
            capability=PLANNER_EXHAUSTED_CAPABILITY,
            triggered_by="planner:exhausted",
            intent=";".join(exhausted_issue_kinds),
        )
    return None


def is_planner_exhausted(pending: Optional[PendingAction]) -> bool:
    """Return True when the planner signalled an information-exhaustion deadlock."""
    return (
        pending is not None
        and getattr(pending, "capability", "") == PLANNER_EXHAUSTED_CAPABILITY
    )


def bump_issue_registry(
    registry: Dict[str, int],
    action: PendingAction,
) -> None:
    """Increment eval count for the issue that triggered this action."""
    key = action.triggered_by
    if key:
        registry[key] = registry.get(key, 0) + 1


def bump_conflict_registry(
    registry: Dict[str, int],
    action: PendingAction,
) -> None:
    """Backward-compatible alias for issue registry accounting."""
    bump_issue_registry(registry, action)
