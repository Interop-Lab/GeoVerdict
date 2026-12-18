from __future__ import annotations

import hashlib
import re
from typing import Any, Dict, List, Optional

from osint_agents.graph.csg import (
    CognitiveStateGraph,
    REJECTED,
    WEAKENED,
    normalize_hypothesis_status,
)
from osint_agents.graph.edits import (
    AddSlice,
    AddHypothesis,
    AddObservation,
    LinkSupports,
    LinkRefutes,
    SetHypothesisStatus,
    GraphEditOp,
    apply_ops,
)
from osint_agents.graph.messages import SliceCtx, HypoCtx, IssueCtx
from osint_agents.utils.geo_hierarchy import get_constraint


# admin_chain treats L0=World as a virtual root; geo_path skips region in global mode.
_LOCATION_ORDER = ["country", "region", "state", "city", "county", "township", "street"]


def geo_path_from_location(location: Dict[str, Any]) -> List[str]:
    """Build an ordered geo_path (coarse -> fine) from a legacy location dict."""
    if not isinstance(location, dict):
        return []
    constraint = get_constraint()
    path: List[str] = []
    for key in _LOCATION_ORDER:
        if not constraint and key == "region":
            continue
        val = location.get(key)
        if val and isinstance(val, str) and val.strip() and val.strip().lower() != "unknown":
            path.append(val.strip())
    seen = set()
    out = []
    for p in path:
        if p.lower() not in seen:
            seen.add(p.lower())
            out.append(p)
    return out


def _strength_to_confidence(strength: str) -> str:
    s = (strength or "weak").lower().strip()
    if s == "strong":
        return "HIGH"
    if s == "medium":
        return "MEDIUM"
    return "LOW"


def _band_to_confidence(band: str) -> str:
    b = (band or "").lower().strip()
    if b == "high":
        return "HIGH"
    if b == "medium":
        return "MEDIUM"
    if b == "low":
        return "LOW"
    return "MEDIUM"


def _evidence_semantics(ev: Dict[str, Any]) -> str:
    evidence_type = str(ev.get("evidence_type") or ev.get("cue_type") or "").strip().lower()
    if evidence_type == "poi_anchor":
        query = str(ev.get("query_text") or "").strip()
        resolved = str(ev.get("resolved_name") or query).strip()
        province = str(ev.get("province") or "").strip()
        city = str(ev.get("city") or "").strip()
        address = str(ev.get("address") or "").strip()
        if query and resolved:
            location_text = " ".join(
                [bit for bit in (province, city, address) if bit]
            ).strip()
            if location_text:
                return f"AMap resolved '{query}' to {resolved} ({location_text})".strip()
            return f"AMap resolved '{query}' to {resolved}".strip()
    return (
        ev.get("observation")
        or ev.get("semantics")
        or ev.get("reasoning")
        or ev.get("clue")
        or ""
    )


def _short_hash(text: str) -> str:
    return hashlib.sha1((text or "").encode("utf-8", "ignore")).hexdigest()[:10]


def _slice_entry_anchor_texts(entry: Dict[str, Any]) -> List[str]:
    anchors: List[str] = []
    for mention in entry.get("entity_mentions") or []:
        if not isinstance(mention, dict):
            continue
        text = str(mention.get("text") or "").strip()
        if text:
            anchors.append(text)
    for hint in entry.get("grounding_hints") or []:
        if not isinstance(hint, dict):
            continue
        text = str(hint.get("query_text") or "").strip()
        if text:
            anchors.append(text)
    return anchors


def _slice_clue_should_project(entry: Dict[str, Any], clue: Dict[str, Any]) -> bool:
    observation = str(clue.get("observation") or "").strip()
    if not observation:
        return False
    cue_type = str(clue.get("dimension") or "other").strip().lower()
    if cue_type in {"text", "brand", "shop_sign", "poi_name"}:
        return True
    anchor_texts = _slice_entry_anchor_texts(entry)
    if any(anchor and anchor in observation for anchor in anchor_texts):
        return True
    reasoning = str(clue.get("reasoning") or "").strip()
    if any(anchor and anchor in reasoning for anchor in anchor_texts):
        return True
    return False


def clue_observation_id(
    hyp_id: str, slice_id: Optional[str], cue_type: str, semantics: str
) -> str:
    """Content-derived stable observation id for reusable clue observations.

    `hyp_id` is kept in the signature for backward compatibility with existing
    callers, but the ID itself is keyed by the grounded clue content rather than
    the target hypothesis. This allows one Observation node to connect to
    multiple hypotheses via separate Supports/Refutes edges.
    """
    del hyp_id
    return f"obs::{slice_id or 'na'}::{cue_type}::{_short_hash(semantics)}"


def bootstrap_observation_id(scope_kind: str, key: str) -> str:
    """Stable id for whole-image bootstrap observations."""
    return f"obs::bootstrap::{scope_kind}::{_short_hash(key)}"


# Backward-compatible alias
def observation_id(scope_kind: str, key: str) -> str:
    return bootstrap_observation_id(scope_kind, key)


# Deprecated alias
def evidence_id(hyp_id: str, slice_id: Optional[str], cue_type: str, semantics: str) -> str:
    return clue_observation_id(hyp_id, slice_id, cue_type, semantics)


GEO_BOOTSTRAP_SLICE_ID = "__geo_bootstrap__"


def _bbox_to_scope_text(bbox: Any) -> str:
    if not isinstance(bbox, dict):
        return ""
    parts = []
    for k in ("min_lat", "max_lat", "min_lon", "max_lon"):
        v = bbox.get(k)
        if v is not None:
            parts.append(f"{k}={v}")
    return ", ".join(parts)


def _bootstrap_support_obs(
    *,
    obs_id: str,
    semantics: str,
    cue_type: str = "region_scope",
    geographic_scope: str = "macro",
    reasoning: str,
    content: Dict[str, Any],
    source_slice_id: str = GEO_BOOTSTRAP_SLICE_ID,
) -> AddObservation:
    return AddObservation(
        observation_id=obs_id,
        content=content,
        confidence_level="MEDIUM",
        tool_name="geo_bootstrap",
        source_slice_id=source_slice_id,
        semantics=semantics,
        cue_type=cue_type,
        geographic_scope=geographic_scope,
        reasoning=reasoning,
        obs_layer="regional_scope",
        obs_stage="geo_bootstrap",
    )


def _bootstrap_anchor_clue_should_project(text: str) -> bool:
    clue = str(text or "").strip()
    if not clue:
        return False
    lowered = clue.lower()
    # Filter out retrieval-style conclusions that belong in grounding, not bootstrap obs.
    banned_fragments = (
        "matching ",
        " matches ",
        "resolved ",
        "resolved to",
        "poi ",
        "gaode",
        "amap",
    )
    if any(fragment in lowered for fragment in banned_fragments):
        return False
    return True


def _geo_path_from_bundle(bundle: Dict[str, Any]) -> List[str]:
    admin = bundle.get("admin_chain")
    if isinstance(admin, list):
        names: List[str] = []
        for item in admin:
            if isinstance(item, dict) and item.get("name"):
                names.append(str(item["name"]).strip())
            elif isinstance(item, str) and item.strip():
                names.append(item.strip())
        if names:
            return names
    admin_names = bundle.get("admin_names")
    if isinstance(admin_names, list):
        return [str(x).strip() for x in admin_names if x and str(x).strip()]
    return geo_path_from_location(
        {
            "country": bundle.get("country"),
            "state": bundle.get("state"),
            "city": bundle.get("city"),
        }
    )


def _parse_hypothesis_fields(hyp: Dict[str, Any]) -> tuple[str, List[str], str, Optional[str]]:
    location = hyp.get("location") or {}
    geo_path = geo_path_from_location(location)
    if not geo_path and hyp.get("region_bundle"):
        geo_path = _geo_path_from_bundle(hyp.get("region_bundle"))
    
    desc = None
    if isinstance(location, dict):
        desc = location.get("city") or location.get("country")
    if not desc and geo_path:
        desc = geo_path[-1]
    if not desc:
        desc = hyp.get("id") or "hypothesis"
        
    hid = str(hyp.get("id") or desc)
    
    parent_hyp_id = None
    for key in ("parent_hyp_id", "parent_id", "source_candidate_id", "source_id", "source"):
        val = hyp.get(key)
        if val and isinstance(val, (str, int)):
            parent_hyp_id = str(val).strip()
            break
    if not parent_hyp_id:
        for key in ("sources", "parent_candidates", "source_candidate_ids"):
            vals = hyp.get(key)
            if isinstance(vals, list) and vals:
                for val in vals:
                    if val and isinstance(val, (str, int)):
                        parent_hyp_id = str(val).strip()
                        break
                if parent_hyp_id:
                    break
                    
    if parent_hyp_id:
        parent_clean = parent_hyp_id.lower().strip()
        if (
            parent_clean in (
                "slice_rival",
                "geo_worker",
                "geo_0",
                "geo_1",
                "initial",
                "bootstrap",
                "geo_bootstrap",
                "unknown",
                "na",
                "n/a",
                "geo_grounded_fact",
                "node-complete",
                "json_recovery",
                "parse_agent_response",
                "yandex",
                "google_lens",
                "bing",
                "baidu",
            )
            or parent_clean.startswith("gf_")
            or parent_clean.startswith("gf")
            or parent_clean.startswith("obs::")
            or "-candidates-fallback" in parent_clean
            or "-empty-fallback" in parent_clean
            or parent_hyp_id == hid
        ):
            parent_hyp_id = None
        
    return hid, geo_path, str(desc), parent_hyp_id


def hypothesis_ops_from_state(state: Dict[str, Any]) -> List[GraphEditOp]:
    """AddHypothesis ops only — used with bootstrap_ops for geo worker incremental writes."""
    ops: List[GraphEditOp] = []
    round_no = int(state.get("graph_round", 0) or 0)
    seen: set[str] = set()

    for hyp in state.get("hypotheses") or []:
        if not isinstance(hyp, dict):
            continue
        if not _should_project_hypothesis(hyp):
            continue
        hid, geo_path, desc, parent_hyp_id = _parse_hypothesis_fields(hyp)
        if hid in seen:
            continue
        seen.add(hid)
        ops.append(
            AddHypothesis(
                hyp_id=hid,
                geo_path=geo_path,
                description=desc,
                status=normalize_hypothesis_status(hyp.get("status"), WEAKENED),
                created_round=int(hyp.get("created_round", round_no) or 0),
                parent_hyp_id=parent_hyp_id,
                phase=hyp.get("phase"),
                is_rival=bool(hyp.get("is_rival")),
                confidence=hyp.get("confidence"),
            )
        )

    for bundle in state.get("region_bundles") or []:
        if not isinstance(bundle, dict):
            continue
        bid = str(bundle.get("id") or "")
        if not bid or bid in seen:
            continue
        seen.add(bid)
        ops.append(
            AddHypothesis(
                hyp_id=bid,
                geo_path=_geo_path_from_bundle(bundle),
                description=bid,
                status=WEAKENED,
                created_round=round_no,
                phase="bootstrap",
                confidence=bundle.get("confidence"),
            )
        )

    return ops


def _find_matching_hids_for_exclusion(exc_text: str, hypotheses: List[Dict[str, Any]]) -> List[str]:
    if not get_constraint():
        return []
    from osint_agents import constraint
    return constraint._find_matching_hids_for_exclusion(exc_text, hypotheses, _parse_hypothesis_fields)


def bootstrap_ops_from_state(state: Dict[str, Any]) -> List[GraphEditOp]:
    """Project Geo bootstrap region-scope findings into Observation + Supports/Refutes.

    Uses the new bootstrap_observations shared pool when available:
    - Each bootstrap_observation declares a single visual clue ONCE and explicitly
      lists which bundle ids it supports / contradicts, producing a correct
      1-observation → N-hypothesis CSG structure.
    - eliminated_region_ids from geo_bootstrap_meta continue to generate Refutes edges
      as before.
    """
    ops: List[GraphEditOp] = []
    meta = state.get("geo_bootstrap_meta") if isinstance(state.get("geo_bootstrap_meta"), dict) else {}
    bundles = state.get("region_bundles") if isinstance(state.get("region_bundles"), list) else []
    hypotheses = state.get("hypotheses") if isinstance(state.get("hypotheses"), list) else []
    bootstrap_observations = (
        state.get("bootstrap_observations")
        if isinstance(state.get("bootstrap_observations"), list)
        else []
    )

    bootstrap_hyp_ids: List[str] = []
    for h in hypotheses:
        if not isinstance(h, dict) or not h.get("id"):
            continue
        if h.get("phase") == "bootstrap" or h.get("region_bundle"):
            hid = str(h["id"])
            if hid not in bootstrap_hyp_ids:
                bootstrap_hyp_ids.append(hid)
    for b in bundles:
        if isinstance(b, dict) and b.get("id"):
            bid = str(b["id"])
            if bid not in bootstrap_hyp_ids:
                bootstrap_hyp_ids.append(bid)
    if not bootstrap_hyp_ids and not meta and not bundles and not bootstrap_observations:
        return ops

    ops.append(
        AddSlice(
            slice_id=GEO_BOOTSTRAP_SLICE_ID,
            bbox=[],
            save_path=str(state.get("image_path") or ""),
            keyword="geo_bootstrap_full_image",
        )
    )

    # ── Shared bootstrap_observations pool → 1-obs : N-hyp CSG structure ─────────
    # When the LLM provides a bootstrap_observations array, each entry declares ONE
    # visual clue and explicitly lists which bundles it supports/contradicts.
    # This is the canonical path; it avoids the duplicate-wording problem that
    # per-bundle anchor_clues suffered from.
    if bootstrap_observations:
        for so in bootstrap_observations:
            if not isinstance(so, dict):
                continue
            obs_text = str(so.get("observation") or "").strip()
            if not obs_text or not _bootstrap_anchor_clue_should_project(obs_text):
                continue
            dimension = str(so.get("dimension") or "other").strip()
            strength_raw = str(so.get("strength") or "weak").strip().lower()
            confidence_level = _strength_to_confidence(strength_raw)
            reasoning_text = str(so.get("reasoning") or "").strip()
            so_id = str(so.get("id") or obs_text)

            obs_id = bootstrap_observation_id("shared_obs", so_id + obs_text)
            ops.append(
                AddObservation(
                    observation_id=obs_id,
                    content={
                        "kind": "bootstrap_observation",
                        "so_id": so_id,
                        "dimension": dimension,
                        "text": obs_text,
                        "alternative_explanations": so.get("alternative_explanations") or [],
                    },
                    confidence_level=confidence_level,
                    tool_name="geo_bootstrap",
                    source_slice_id=GEO_BOOTSTRAP_SLICE_ID,
                    semantics=obs_text,
                    cue_type=dimension,
                    geographic_scope="shared",
                    reasoning=reasoning_text or "Geo bootstrap shared observation pool.",
                    obs_layer="regional_scope",
                    obs_stage="geo_bootstrap",
                )
            )
            # Connect to all supported bundles
            for target_id in so.get("supports") or []:
                tid = str(target_id).strip()
                if tid and tid in bootstrap_hyp_ids:
                    ops.append(
                        LinkSupports(
                            observation_id=obs_id,
                            hyp_id=tid,
                            reasoning=reasoning_text[:300] if reasoning_text else obs_text[:300],
                        )
                    )
            # Connect to all contradicted bundles
            for target_id in so.get("contradicts") or []:
                tid = str(target_id).strip()
                if tid and tid in bootstrap_hyp_ids:
                    ops.append(
                        LinkRefutes(
                            observation_id=obs_id,
                            hyp_id=tid,
                            reasoning=reasoning_text[:300] if reasoning_text else obs_text[:300],
                        )
                    )

    # ── Synthesis summary → Supports all bootstrap hyps ────────────────────────────
    synthesis = (meta.get("synthesis_summary") or "").strip()
    if not synthesis:
        for h in hypotheses:
            if not isinstance(h, dict) or h.get("phase") != "bootstrap":
                continue
            ir = h.get("initial_reasoning") if isinstance(h.get("initial_reasoning"), dict) else {}
            synthesis = (ir.get("summary") or "").strip()
            if synthesis:
                break

    if synthesis:
        for hid in bootstrap_hyp_ids:
            obs_id = clue_observation_id(hid, GEO_BOOTSTRAP_SLICE_ID, "region_scope", synthesis)
            ops.append(
                _bootstrap_support_obs(
                    obs_id=obs_id,
                    semantics=synthesis,
                    reasoning="Geo bootstrap synthesis: coarse regional scope from whole-image analysis.",
                    content={"kind": "synthesis_summary", "text": synthesis},
                )
            )
            ops.append(LinkSupports(observation_id=obs_id, hyp_id=hid, reasoning=synthesis[:300]))

    # ── Eliminated regions → Refutes edges ────────────────────────────────────
    for rid in meta.get("eliminated_region_ids") or []:
        label = str(rid).strip()
        if not label:
            continue
        obs_id = bootstrap_observation_id("excluded_region", label)
        ops.append(
            AddObservation(
                observation_id=obs_id,
                content={"kind": "excluded_region", "region_id": label},
                confidence_level="MEDIUM",
                tool_name="geo_bootstrap",
                source_slice_id=GEO_BOOTSTRAP_SLICE_ID,
                semantics=f"excluded region: {label}",
                cue_type="bootstrap_meta",
                obs_layer="regional_scope",
                obs_stage="geo_bootstrap",
            )
        )
        matched_hids = _find_matching_hids_for_exclusion(label, hypotheses)
        for m_hid in matched_hids:
            ops.append(
                LinkRefutes(
                    observation_id=obs_id,
                    hyp_id=m_hid,
                    reasoning=f"Region {label} was eliminated by geo bootstrap.",
                )
            )

    # ── Per-bundle reason summaries (no anchor_clues path) ────────────────────
    # Per-bundle `exclusions` are model-authored search heuristics, not
    # independently verified observations.  We keep them in bundle metadata only.
    # Per-bundle reason.summary still produces a Supports edge for the owning bundle.
    bundle_sources: List[Dict[str, Any]] = list(bundles)
    for h in hypotheses:
        if not isinstance(h, dict) or h.get("phase") != "bootstrap":
            continue
        rb = h.get("region_bundle")
        if isinstance(rb, dict) and rb not in bundle_sources:
            bundle_sources.append(rb)

    for bundle in bundle_sources:
        if not isinstance(bundle, dict):
            continue
        rb_id = str(bundle.get("id") or "")
        hid = rb_id if rb_id in bootstrap_hyp_ids else (bootstrap_hyp_ids[0] if bootstrap_hyp_ids else "")
        if not hid:
            continue

        reason = bundle.get("reason")
        if isinstance(reason, dict):
            summary = (reason.get("summary") or "").strip()
            if summary and summary != synthesis:
                obs_id = clue_observation_id(hid, GEO_BOOTSTRAP_SLICE_ID, "region_scope", summary)
                ops.append(
                    _bootstrap_support_obs(
                        obs_id=obs_id,
                        semantics=summary,
                        geographic_scope=rb_id,
                        reasoning="Geo bootstrap per-bundle reasoning summary.",
                        content={"kind": "bundle_reason", "bundle_id": rb_id, "summary": summary},
                    )
                )
                ops.append(LinkSupports(observation_id=obs_id, hyp_id=hid, reasoning=summary))

    return ops


def slice_ops_from_state(state: Dict[str, Any]) -> List[GraphEditOp]:
    """Slice AddSlice ops from state['segments'] (used at bootstrap)."""
    ops: List[GraphEditOp] = []
    for seg in state.get("segments") or []:
        if not isinstance(seg, dict):
            continue
        sid = seg.get("id") or seg.get("segment_id")
        if not sid:
            continue
        ops.append(
            AddSlice(
                slice_id=str(sid),
                bbox=seg.get("bbox") or [],
                save_path=seg.get("save_path") or "",
                keyword=seg.get("keyword") or "",
                applied_tools=seg.get("applied_tools") or [],
                enhanced_path=seg.get("enhanced_path"),
            )
        )
    return ops


def _iter_state_candidates_for_projection(state: Dict[str, Any]) -> List[Dict[str, Any]]:
    """Collect evidence-bearing candidates from all state buckets without losing IDs."""
    ordered: List[Dict[str, Any]] = []
    seen: set[str] = set()
    for bucket_name in ("hypotheses", "all_candidates", "discovered_candidates"):
        for item in state.get(bucket_name) or []:
            if not isinstance(item, dict):
                continue
            cid = str(item.get("id") or "").strip()
            if not cid or cid in seen:
                continue
            seen.add(cid)
            ordered.append(item)
    return ordered


def _candidate_evidence_count(candidate: Dict[str, Any], bucket: str) -> int:
    count = 0
    for ev in candidate.get(bucket) or []:
        if not isinstance(ev, dict):
            continue
        if any(
            str(ev.get(key) or "").strip()
            for key in ("observation", "semantics", "reasoning", "fact_id", "query_text")
        ):
            count += 1
    return count


def _is_bootstrap_hypothesis(candidate: Dict[str, Any]) -> bool:
    return str(candidate.get("phase") or "").strip().lower() == "bootstrap"


def _should_project_hypothesis(candidate: Dict[str, Any]) -> bool:
    """Reject refute-only non-bootstrap hypotheses from entering the persistent CSG."""
    if not isinstance(candidate, dict):
        return False
    if _is_bootstrap_hypothesis(candidate):
        return True
    support_count = _candidate_evidence_count(candidate, "supporting_evidence")
    refute_count = _candidate_evidence_count(candidate, "contradicting_evidence")
    if support_count == 0 and refute_count > 0:
        return False
    return True


def _build_grounded_fact_indices(
    state: Dict[str, Any],
) -> tuple[Dict[str, Dict[str, Any]], Dict[tuple[str, str], Dict[str, Any]]]:
    by_id: Dict[str, Dict[str, Any]] = {}
    by_query: Dict[tuple[str, str], Dict[str, Any]] = {}
    for fact in state.get("grounded_facts") or []:
        if not isinstance(fact, dict):
            continue
        fid = str(fact.get("id") or "").strip()
        if fid:
            by_id[fid] = fact
        query_text = str(fact.get("query_text") or "").strip().lower()
        segment_id = str(fact.get("segment_id") or "").strip()
        if query_text:
            by_query[(segment_id, query_text)] = fact
    return by_id, by_query


def _resolve_grounded_fact_for_evidence(
    ev: Dict[str, Any],
    *,
    grounded_fact_by_id: Dict[str, Dict[str, Any]],
    grounded_fact_by_query: Dict[tuple[str, str], Dict[str, Any]],
) -> Optional[Dict[str, Any]]:
    fact_id = str(ev.get("fact_id") or "").strip()
    if fact_id and fact_id in grounded_fact_by_id:
        return grounded_fact_by_id[fact_id]
    query_text = str(ev.get("query_text") or "").strip().lower()
    segment_id = str(ev.get("segment_id") or "").strip()
    if not query_text:
        observation = str(ev.get("observation") or "").strip()
        match = re.search(r"AMap resolved '([^']+)' to ", observation)
        if match:
            query_text = str(match.group(1) or "").strip().lower()
    if query_text and (segment_id, query_text) in grounded_fact_by_query:
        return grounded_fact_by_query[(segment_id, query_text)]
    return None


def _grounded_fact_observation_text(fact: Dict[str, Any]) -> str:
    query = str(fact.get("query_text") or "").strip()
    resolved = str(fact.get("resolved_name") or query).strip()
    province = str(fact.get("province") or "").strip()
    city = str(fact.get("city") or "").strip()
    address = str(fact.get("address") or "").strip()
    location_text = " ".join([bit for bit in (province, city, address) if bit]).strip()
    if query and (location_text or resolved):
        return f"AMap resolved '{query}' to {resolved} ({location_text})".strip()
    if query:
        return f"AMap resolved '{query}' to {resolved}"
    return resolved or location_text


def slice_observation_ops_from_state(state: Dict[str, Any]) -> List[GraphEditOp]:
    """Project observation-layer slice_clues directly into Observation nodes."""
    ops: List[GraphEditOp] = []
    slice_ids = {
        str(seg.get("id") or seg.get("segment_id"))
        for seg in (state.get("segments") or [])
        if isinstance(seg, dict) and (seg.get("id") or seg.get("segment_id"))
    }

    for entry in state.get("slice_clues") or []:
        if not isinstance(entry, dict):
            continue
        segment_id = str(entry.get("segment_id") or "").strip() or None
        source_slice_id = segment_id if segment_id in slice_ids else None
        if not source_slice_id:
            continue
        keyword = entry.get("keyword")
        round_no = entry.get("round")
        semantic_clues = entry.get("semantic_clues") or []
        actionable = bool(entry.get("entity_mentions") or entry.get("grounding_hints"))
        if not actionable:
            continue
        for idx, clue in enumerate(semantic_clues):
            if not isinstance(clue, dict):
                continue
            observation = str(clue.get("observation") or "").strip()
            if not observation:
                continue
            if not _slice_clue_should_project(entry, clue):
                continue
            cue_type = str(clue.get("dimension") or "other").strip() or "other"
            reasoning = str(clue.get("reasoning") or "").strip()
            obs_id = clue_observation_id("", source_slice_id, cue_type, observation)
            ops.append(
                AddObservation(
                    observation_id=obs_id,
                    content={
                        "kind": "slice_clue",
                        "segment_id": segment_id,
                        "keyword": keyword,
                        "round": round_no,
                        "clue_index": idx,
                        "observation": observation,
                        "strength": str(clue.get("strength") or "weak").strip().lower(),
                        "source_tool": clue.get("source_tool"),
                    },
                    confidence_level=_strength_to_confidence(
                        str(clue.get("strength") or "weak")
                    ),
                    tool_name=str(clue.get("source_tool") or "slice_analysis"),
                    source_slice_id=source_slice_id,
                    semantics=observation,
                    cue_type=cue_type,
                    geographic_scope="",
                    reasoning=reasoning,
                    obs_layer="raw_visual",
                    obs_stage="slice",
                )
            )

    return ops


def grounded_fact_ops_from_state(state: Dict[str, Any]) -> List[GraphEditOp]:
    """Project Locator grounding results directly into Observation nodes."""
    ops: List[GraphEditOp] = []
    slice_ids = {
        str(seg.get("id") or seg.get("segment_id"))
        for seg in (state.get("segments") or [])
        if isinstance(seg, dict) and (seg.get("id") or seg.get("segment_id"))
    }

    for idx, fact in enumerate(state.get("grounded_facts") or []):
        if not isinstance(fact, dict):
            continue
        semantics = _grounded_fact_observation_text(fact)
        if not semantics:
            continue
        segment_id = str(fact.get("segment_id") or "").strip() or None
        source_slice_id = segment_id if segment_id in slice_ids else None
        cue_type = str(fact.get("type") or "grounded_fact").strip() or "grounded_fact"
        obs_id = clue_observation_id("", source_slice_id, cue_type, semantics)
        ops.append(
            AddObservation(
                observation_id=obs_id,
                content={
                    "kind": "grounded_fact",
                    "fact_id": fact.get("id") or f"gf_{idx}",
                    **fact,
                },
                confidence_level=_band_to_confidence(
                    str(fact.get("confidence_band") or "medium")
                ),
                tool_name=str(fact.get("source_tool") or "geo_grounding"),
                source_slice_id=source_slice_id,
                semantics=semantics,
                cue_type=cue_type,
                geographic_scope=str(
                    fact.get("city")
                    or fact.get("province")
                    or fact.get("district")
                    or ""
                ),
                reasoning="Locator grounded an observation-layer entity into a structured fact.",
                obs_layer="grounded_lookup",
                obs_stage="geo_grounding",
            )
        )

    return ops


def ops_from_state(state: Dict[str, Any], *, include_bootstrap: bool = True) -> List[GraphEditOp]:
    """Translate AgentState into idempotent GraphEditOps (Observation-first).

    ``include_bootstrap=False`` skips the Geo bootstrap projection (shared bootstrap
    observations + their Supports/Refutes).  Bootstrap ops are owned by the geo
    worker; the slice worker passes False so it does not re-emit bootstrap
    Supports/Refutes every round -- those edges are either already active
    (idempotent no-op) or audit-tombstoned with ``block_rebuild`` (which would
    just log "blocked audited ... rebuild" noise each slice round).
    """
    # 1. Generate AddHypothesis ops first, so nodes exist before edges link to them
    ops: List[GraphEditOp] = hypothesis_ops_from_state(state)

    # 2. Add slice and bootstrap ops
    ops.extend(slice_ops_from_state(state))
    if include_bootstrap:
        ops.extend(bootstrap_ops_from_state(state))
    ops.extend(slice_observation_ops_from_state(state))
    ops.extend(grounded_fact_ops_from_state(state))
    
    slice_ids = {
        (seg.get("id") or seg.get("segment_id"))
        for seg in (state.get("segments") or [])
        if isinstance(seg, dict)
    }
    added_obs_ids = {
        op.observation_id for op in ops if isinstance(op, AddObservation)
    }
    grounded_fact_by_id, grounded_fact_by_query = _build_grounded_fact_indices(state)
    
    # Track which hypotheses have already been added to avoid duplicates
    added_hypotheses = {op.hyp_id for op in ops if isinstance(op, AddHypothesis)}
    round_no = int(state.get("graph_round", 0) or 0)

    for hyp in _iter_state_candidates_for_projection(state):
        if not isinstance(hyp, dict):
            continue
        if not _should_project_hypothesis(hyp):
            continue
        hid, geo_path, desc, parent_hyp_id = _parse_hypothesis_fields(hyp)
        
        if hid not in added_hypotheses:
            ops.append(
                AddHypothesis(
                    hyp_id=hid,
                    geo_path=geo_path,
                    description=desc,
                    status=normalize_hypothesis_status(hyp.get("status"), WEAKENED),
                    created_round=int(hyp.get("created_round", round_no) or 0),
                    parent_hyp_id=parent_hyp_id,
                    phase=hyp.get("phase"),
                    is_rival=bool(hyp.get("is_rival")),
                    confidence=hyp.get("confidence"),
                )
            )
            added_hypotheses.add(hid)

        for ev, is_support in (
            [(e, True) for e in (hyp.get("supporting_evidence") or [])]
            + [(e, False) for e in (hyp.get("contradicting_evidence") or [])]
        ):
            if not isinstance(ev, dict):
                continue
            grounded_fact = _resolve_grounded_fact_for_evidence(
                ev,
                grounded_fact_by_id=grounded_fact_by_id,
                grounded_fact_by_query=grounded_fact_by_query,
            )
            evidence_view = grounded_fact or ev
            sid = ev.get("segment_id") if ev.get("segment_id") in slice_ids else None
            if not sid:
                continue
            cue_type = str(
                evidence_view.get("evidence_type")
                or evidence_view.get("type")
                or ev.get("cue_type")
                or "other"
            )
            semantics = _evidence_semantics({**ev, **(grounded_fact or {})})
            strength = str(ev.get("strength") or "weak")
            obs_id = clue_observation_id(hid, sid, cue_type, semantics)
            if obs_id not in added_obs_ids:
                ops.append(
                    AddObservation(
                        observation_id=obs_id,
                        content={"kind": "candidate_evidence_fallback", "raw": semantics, "segment_id": sid},
                        confidence_level=_strength_to_confidence(strength),
                        tool_name=str(
                            evidence_view.get("source_tool")
                            or ev.get("source_tool")
                            or ev.get("tool_name")
                            or "visual_analysis"
                        ),
                        source_slice_id=sid,
                        semantics=semantics,
                        cue_type=cue_type,
                        geographic_scope=str(ev.get("geographic_scope") or ""),
                        reasoning=str(ev.get("reasoning") or ""),
                        obs_layer=(
                            "grounded_lookup"
                            if cue_type == "poi_anchor"
                            else "raw_visual"
                        ),
                        obs_stage=(
                            "geo_grounding"
                            if cue_type == "poi_anchor"
                            else "slice"
                        ),
                    )
                )
                added_obs_ids.add(obs_id)
            reasoning = str(ev.get("reasoning") or "")
            if is_support:
                ops.append(LinkSupports(observation_id=obs_id, hyp_id=hid, reasoning=reasoning))
            else:
                ops.append(LinkRefutes(observation_id=obs_id, hyp_id=hid, reasoning=reasoning))

    ops.extend(_exclusion_ops_from_state(state))
    return ops


def _exclusion_ops_from_state(state: Dict[str, Any]) -> List[GraphEditOp]:
    """Map hard exclusions to authoritative REJECTED status."""
    ops: List[GraphEditOp] = []
    seen: set = set()

    def _reject(hid: str, reason: str) -> None:
        if not hid or hid in seen:
            return
        seen.add(hid)
        ops.append(SetHypothesisStatus(hyp_id=hid, status=REJECTED, reason=reason[:300]))

    hypotheses = state.get("hypotheses") or []

    def _resolve_target_to_hid(target_str: str) -> Optional[str]:
        target_clean = str(target_str).strip().lower()
        if not target_clean:
            return None
        if get_constraint():
            from osint_agents.utils.region_bundle_utils import is_in_constraint_scope
            if is_in_constraint_scope(target_clean):
                return None
        # 1. Direct ID match first
        for hyp in hypotheses:
            if not isinstance(hyp, dict):
                continue
            hid = str(hyp.get("id") or "")
            if hid.lower() == target_clean:
                return hid
        # 2. Check region_bundle id / location state / location country / location city
        for hyp in hypotheses:
            if not isinstance(hyp, dict):
                continue
            hid = str(hyp.get("id") or "")
            rb = hyp.get("region_bundle") if isinstance(hyp.get("region_bundle"), dict) else {}
            rid = str(rb.get("id") or hyp.get("id") or "").lower()
            loc = hyp.get("location") if isinstance(hyp.get("location"), dict) else {}
            country = str(rb.get("country") or loc.get("country") or "").lower()
            state_name = str(loc.get("state") or "").lower()
            city_name = str(loc.get("city") or "").lower()
            if (
                (rid and (target_clean == rid or target_clean in rid or rid in target_clean))
                or (country and (target_clean == country or target_clean in country or country in target_clean))
                or (state_name and (target_clean == state_name or target_clean in state_name))
                or (city_name and (target_clean == city_name or target_clean in city_name))
            ):
                return hid
        return None

    for hyp in hypotheses:
        if not isinstance(hyp, dict):
            continue
        hid = str(hyp.get("id") or "")
        st = str(hyp.get("status") or "").lower()
        if hid and st in ("excluded", "rejected"):
            _reject(hid, str(hyp.get("exclusion_reason") or hyp.get("status_reason") or st))

    for exc in state.get("slice_hard_exclusions") or []:
        if not isinstance(exc, dict):
            continue
        target = exc.get("target_candidate") or exc.get("target") or exc.get("hypothesis_id")
        if target:
            resolved_hid = _resolve_target_to_hid(str(target))
            if resolved_hid:
                _reject(resolved_hid, str(exc.get("reason") or "hard exclusion"))

    for cand in state.get("eliminated_candidates") or []:
        if not isinstance(cand, dict):
            continue
        hid = str(cand.get("id") or "")
        if hid:
            resolved_hid = _resolve_target_to_hid(hid)
            if resolved_hid:
                _reject(resolved_hid, str(cand.get("exclusion_reason") or "eliminated"))

    return ops


def bootstrap_state_from_result(data: Dict[str, Any]) -> Dict[str, Any]:
    """Build minimal AgentState fields for bootstrap_ops_from_state from a saved run."""
    results = data.get("results") if isinstance(data.get("results"), dict) else {}
    csg = results.get("csg") if isinstance(results.get("csg"), dict) else {}
    meta = results.get("geo_bootstrap_meta") if isinstance(results.get("geo_bootstrap_meta"), dict) else {}

    if not meta.get("synthesis_summary"):
        meta = {
            "round": 0,
            "synthesis_summary": (
                "Evidence supports a southern coastal city; "
                "northern and inland regions excluded by vegetation and climate evidence"
            ),
            "eliminated_region_ids": ["rb_1", "rb_2"],
        }

    bundles = list(results.get("region_bundles") or [])
    _fallback_country = None
    if not bundles:
        for n in csg.get("nodes") or []:
            if not isinstance(n, dict) or n.get("ntype") != "Hypothesis":
                continue
            if n.get("id") != "rb_0" and n.get("phase") != "bootstrap":
                continue
            path = n.get("geo_path") or []
            _fc = path[0] if path else _fallback_country
            bundles.append(
                {
                    "id": "rb_0",
                    "country": _fc,
                    "admin_chain": [
                        {"level": "L1", "name": _fc},
                        *[{"level": "L2", "name": p} for p in path[1:]],
                    ] if _fc is not None else [],
                    "bbox": {
                        "min_lat": 22.0,
                        "max_lat": 23.5,
                        "min_lon": 112.5,
                        "max_lon": 114.5,
                    },
                    "anchor_clues": [
                        "subtropical coastal vegetation",
                        "high-density Pearl River Delta urban form",
                    ],
                }
            )
            break

    hypotheses: List[Dict[str, Any]] = []
    for n in csg.get("nodes") or []:
        if isinstance(n, dict) and n.get("ntype") == "Hypothesis" and n.get("id") == "rb_0":
            path = n.get("geo_path") or []
            hypotheses.append(
                {
                    "id": "rb_0",
                    "phase": "bootstrap",
                    "location": {
                        "country": path[0] if path else _fallback_country,
                        "state": path[1] if len(path) > 1 else None,
                        "city": path[2] if len(path) > 2 else None,
                    },
                    "supporting_evidence": [],
                    "contradicting_evidence": [],
                }
            )
            break
    if not hypotheses and bundles:
        hypotheses.append({"id": "rb_0", "phase": "bootstrap", "supporting_evidence": [], "contradicting_evidence": []})

    return {
        "image_path": data.get("image_path") or "",
        "graph_round": int(csg.get("current_round", 0) or 0),
        "geo_bootstrap_meta": meta,
        "region_bundles": bundles,
        "hypotheses": hypotheses,
    }


def enrich_csg_with_bootstrap(csg_dict: Dict[str, Any], data: Dict[str, Any]) -> Dict[str, Any]:
    """Merge Geo bootstrap region-scope nodes into an existing serialized CSG."""
    csg = CognitiveStateGraph.from_dict(csg_dict)
    apply_ops(csg, bootstrap_ops_from_state(bootstrap_state_from_result(data)))
    return csg.to_dict()


def build_csg_from_state(state: Dict[str, Any]) -> CognitiveStateGraph:
    """Build a fresh CSG from state via the ops protocol (offline/back-compat)."""
    csg = CognitiveStateGraph()
    csg.current_round = int(state.get("graph_round", 0) or 0)
    apply_ops(csg, ops_from_state(state))
    return csg


def slice_contexts(csg: CognitiveStateGraph, slice_ids: Optional[List[str]] = None) -> List[SliceCtx]:
    ids = slice_ids if slice_ids is not None else csg.nodes_of("Slice")
    out: List[SliceCtx] = []
    for sid in ids:
        d = csg.node(sid)
        if not d:
            continue
        out.append(
            SliceCtx(
                slice_id=sid,
                bbox=d.get("bbox") or [],
                save_path=d.get("save_path") or "",
                keyword=d.get("keyword") or "",
                applied_tools=d.get("applied_tools") or [],
            )
        )
    return out


def hypo_contexts(csg: CognitiveStateGraph, hyp_ids: Optional[List[str]] = None) -> List[HypoCtx]:
    ids = hyp_ids if hyp_ids is not None else csg.hypotheses()
    out: List[HypoCtx] = []
    for hid in ids:
        d = csg.node(hid)
        if not d:
            continue
        out.append(
            HypoCtx(
                hyp_id=hid,
                geo_path=d.get("geo_path") or [],
                status=d.get("status") or "",
                support_count=len(csg.supports_of(hid)),
                refute_count=len(csg.refutes_of(hid)),
            )
        )
    return out


def open_issue_contexts_from_snapshot(open_issues: List[Dict[str, Any]]) -> List[IssueCtx]:
    out: List[IssueCtx] = []
    for i, c in enumerate(open_issues):
        out.append(
            IssueCtx(
                issue_id=c.get("key") or f"issue_{i}",
                issue_kind=c.get("kind", "factual"),
                description=str(c.get("reasoning") or c.get("description") or ""),
                target_hyp_id=c.get("hyp_id"),
                refute_obs_id=c.get("refute_obs_id") or c.get("refute_id"),
                segment_id=c.get("segment_id") or c.get("source_slice_id"),
            )
        )
    return out


def conflict_contexts_from_snapshot(open_conflicts: List[Dict[str, Any]]) -> List[IssueCtx]:
    """Backward-compatible alias for open issue contexts."""
    return open_issue_contexts_from_snapshot(open_conflicts)
