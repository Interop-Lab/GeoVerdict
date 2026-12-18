"""Region-bundle helpers for the geo/slice pipeline."""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Tuple

from osint_agents.utils.geo_hierarchy import get_constraint
from osint_agents.utils.json_utils import (
    extract_json_from_text,
    extract_region_bundles_from_text,
    gps_from_geo_candidate,
    safe_json_loads,
)

try:
    from osint_agents import constraint as _constraint  # noqa: F401
    resolve_province = _constraint.resolve_province
    resolve_macro_region = _constraint.resolve_macro_region
    provinces_of_macro_region = _constraint.provinces_of_macro_region
except ImportError:
    _constraint = None

    def resolve_province(name):  # type: ignore[no-redef]
        return None

    def resolve_macro_region(name):  # type: ignore[no-redef]
        return None

    def provinces_of_macro_region(macro):  # type: ignore[no-redef]
        return []


def admin_chain_to_location(admin_chain, country=None):
    """Map a ``{level, name}`` chain into location fields."""
    location = {
        "street": None, "township": None, "city": None, "county": None,
        "state": None, "region": None, "country": country or None,
    }
    field_by_level = {
        "L0": "region", "L1": "country", "L2": "state",
        "L3": "city", "L4": "county", "L5": "township", "L6": "street",
    }
    for entry in admin_chain or []:
        if not isinstance(entry, dict):
            continue
        level = str(entry.get("level") or "").upper()
        name = entry.get("name")
        if not name:
            continue
        name = str(name).strip()
        field = field_by_level.get(level)
        if field:
            location[field] = name
        if level == "L1" and not location.get("country"):
            location["country"] = name
    if country and not location.get("country"):
        location["country"] = country
    return location

if _constraint is not None:
    CONSTRAINT_SCOPE_COUNTRIES = _constraint.CONSTRAINT_SCOPE_COUNTRIES
else:
    CONSTRAINT_SCOPE_COUNTRIES = frozenset()

_CONFIDENCE_TO_FLOAT = {"low": 0.35, "medium": 0.5, "high": 0.65}

# L5+ only allowed after round 0 (geo refinement). L5=township, L6=street (address tail).
_FINE_GRANULARITY = frozenset({"L5", "L6", "L7", "CITY"})


def _normalize_token(value: Any) -> str:
    return str(value or "").strip().lower()


def _reason_dict(source: Dict[str, Any], *, default_summary: str = "") -> Dict[str, Any]:
    reason = source.get("reason", {})
    if not isinstance(reason, dict):
        reason = {}
    return {
        "summary": reason.get("summary", default_summary),
        "evidence_list": reason.get("evidence_list", []),
        "implicit_reasoning_dimensions": reason.get("implicit_reasoning_dimensions", []),
        "geo_chain_of_reasoning": reason.get("geo_chain_of_reasoning", []),
    }


def _max_admin_level(admin_chain: List[Dict[str, Any]]) -> str:
    level = "L0"
    for entry in admin_chain:
        if isinstance(entry, dict):
            lv = str(entry.get("level", "")).upper()
            if lv > level:
                level = lv
    return level


def _provinces_represented(bundle: Dict[str, Any]) -> set[str]:
    """Collect canonical province/region names from admin_chain and location.

    Constraint mode counts provinces, including L0 macro-region expansion.
    Global mode counts L1 country and L2 state names.
    """
    out: set[str] = set()
    constraint = get_constraint()
    for entry in bundle.get("admin_chain") or []:
        if not isinstance(entry, dict):
            continue
        name = entry.get("name")
        if not name:
            continue
        lv = (entry.get("level") or "").upper()
        if lv == "L2":
            out.add((resolve_province(str(name)) or str(name)).lower().strip())
        elif constraint and lv == "L0":
            macro = resolve_macro_region(str(name))
            if macro:
                out.update(p.lower().strip() for p in provinces_of_macro_region(macro))
        elif not constraint and lv == "L1":
            out.add(str(name).lower().strip())
    loc = bundle.get("location") if isinstance(bundle.get("location"), dict) else {}
    if loc.get("state"):
        out.add((resolve_province(str(loc["state"])) or str(loc["state"])).lower().strip())
    if constraint and loc.get("region"):
        macro = resolve_macro_region(str(loc["region"]))
        if macro:
            out.update(p.lower().strip() for p in provinces_of_macro_region(macro))
    if not constraint and loc.get("country"):
        out.add(str(loc["country"]).lower().strip())
    return out


def _granularity_ok(granularity: str, round_num: int) -> Tuple[bool, str]:
    level = (granularity or "").upper()
    if level in ("L0", "L1", "L2", "L3", "L4"):
        return True, ""
    if level in _FINE_GRANULARITY:
        if round_num == 0:
            return False, f"{level} not allowed in round 0 (use L0-L4 for coarse regions)"
        return True, ""
    return False, f"Unknown granularity level: {level}"


def bundle_to_hypothesis(bundle: Dict[str, Any], index: int) -> Dict[str, Any]:
    """Convert one region_bundle to internal hypothesis dict."""
    rb_id = bundle.get("id") or f"rb_{index}"
    country = bundle.get("country") or "Unknown"
    raw_chain = bundle.get("admin_chain") if isinstance(bundle.get("admin_chain"), list) else []
    # Bootstrap bundles are coarse (L0-L4 only); trim finer descriptive levels.
    admin_chain = [
        e for e in raw_chain
        if isinstance(e, dict) and str(e.get("level", "")).upper() in {"L0", "L1", "L2", "L3", "L4"}
    ]
    confidence_band = bundle.get("confidence_band") or "medium"
    clean_bundle = dict(bundle)
    clean_bundle["admin_chain"] = admin_chain
    return {
        "id": rb_id,
        "phase": "bootstrap",
        "region_bundle": clean_bundle,
        "location": admin_chain_to_location(admin_chain, country),
        "gps": gps_from_geo_candidate(bundle),
        "initial_reasoning": _reason_dict(bundle),
        "confidence": _CONFIDENCE_TO_FLOAT.get(str(confidence_band).lower(), 0.5),
        "confidence_band": confidence_band,
        "supporting_evidence": [],
        "contradicting_evidence": [],
        "status": "open",
    }


def bundles_to_hypotheses(bundles: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    return [
        bundle_to_hypothesis(b, i)
        for i, b in enumerate(bundles)
        if isinstance(b, dict)
    ]


def hypothesis_index_by_region_id(
    hypotheses: List[Dict[str, Any]], rb_id: str
) -> Optional[int]:
    if not rb_id:
        return None
    for i, hyp in enumerate(hypotheses):
        rb = hyp.get("region_bundle") if isinstance(hyp.get("region_bundle"), dict) else {}
        if rb.get("id") == rb_id or hyp.get("id") == rb_id:
            return i
    return None


def validate_region_bundles(
    bundles: List[Dict[str, Any]], round_num: int = 0, constraint: Optional[bool] = None
) -> List[str]:
    """Soft validation: return warning strings (caller logs only)."""
    if not bundles:
        return ["No region bundles provided"]
    if constraint is None:
        constraint = get_constraint()

    errors: List[str] = []
    if len(bundles) < 3:
        errors.append(f"Too few bundles: {len(bundles)} (recommend 3-5)")

    provinces: set[str] = set()
    for i, bundle in enumerate(bundles):
        if not isinstance(bundle, dict):
            errors.append(f"Bundle {i}: not a dict")
            continue

        country = bundle.get("country")
        if not country:
            errors.append(f"Bundle {i}: missing country")
        elif constraint and not is_in_constraint_scope(country):
            errors.append(f"Bundle {i}: country '{country}' is outside constraint")

        provinces |= _provinces_represented(bundle)

        ok, msg = _granularity_ok(bundle.get("granularity", ""), round_num)
        if not ok:
            errors.append(f"Bundle {i} ({bundle.get('id', '?')}): {msg}")

        admin_chain = bundle.get("admin_chain", [])
        if not admin_chain:
            errors.append(f"Bundle {i}: missing admin_chain")
        for j, entry in enumerate(admin_chain):
            if not isinstance(entry, dict):
                errors.append(f"Bundle {i}, admin_chain[{j}]: not a dict")
            elif not entry.get("level"):
                errors.append(f"Bundle {i}, admin_chain[{j}]: missing level")
            elif not entry.get("name"):
                errors.append(f"Bundle {i}, admin_chain[{j}]: missing name")

    if len(provinces) < 2:
        scope_label = "provinces/macro-regions" if constraint else "distinct countries/states"
        errors.append(
            f"Too few {scope_label} represented: {len(provinces)} (need at least 2)"
        )
    return errors


def merge_geo_round1_into_hypotheses(
    hypotheses: List[Dict[str, Any]], parsed: Dict[str, Any]
) -> List[Dict[str, Any]]:
    """Apply geo round-1 refined_candidates and eliminated_region_ids."""
    eliminated = set(parsed.get("eliminated_region_ids") or [])
    for hyp in hypotheses:
        rb = hyp.get("region_bundle") if isinstance(hyp.get("region_bundle"), dict) else {}
        rid = rb.get("id") or hyp.get("id")
        if rid and rid in eliminated:
            hyp["status"] = "rejected"

    added: List[Dict[str, Any]] = []
    for i, cand in enumerate(parsed.get("refined_candidates") or []):
        if not isinstance(cand, dict):
            continue
        location = cand.get("location") if isinstance(cand.get("location"), dict) else {}
        derived = cand.get("derived_from") if isinstance(cand.get("derived_from"), list) else []
        new_hyp = {
            "id": cand.get("id") or f"refined_{i}",
            "phase": "refined",
            "region_bundle": cand.get("region_bundle"),
            "location": location,
            "gps": gps_from_geo_candidate(cand),
            "initial_reasoning": _reason_dict(cand),
            "confidence": cand.get("confidence", 0.55),
            "confidence_band": cand.get("confidence_band", "medium"),
            "supporting_evidence": [],
            "contradicting_evidence": [],
            "status": cand.get("status", "open"),
            "derived_from": derived,
        }
        hypotheses.append(new_hyp)
        added.append(new_hyp)

    for hyp in hypotheses:
        if hyp.get("phase") == "bootstrap" and hyp.get("status") == "open":
            strong_c = sum(
                1
                for e in hyp.get("contradicting_evidence", [])
                if e.get("strength") == "strong"
            )
            if strong_c >= 2:
                hyp["status"] = "weakened"

    return added


def is_in_constraint_scope(country: Any) -> bool:
    if not get_constraint():
        return True
    return _constraint.is_in_scope(country)


def rival_hypothesis_in_constraint_scope(rival: Dict[str, Any]) -> bool:
    if not get_constraint():
        return True
    return _constraint.rival_hypothesis_in_scope(rival)


def hard_exclusion_is_actionable(exc: Dict[str, Any]) -> bool:
    target = _normalize_token(exc.get("target") or exc.get("target_candidate"))
    return bool(target)


_RB_ID_RE = re.compile(r"^rb_\d+$")


def _hypothesis_provinces(hyp: Dict[str, Any]) -> set[str]:
    rb = hyp.get("region_bundle") if isinstance(hyp.get("region_bundle"), dict) else {}
    loc = hyp.get("location") if isinstance(hyp.get("location"), dict) else {}
    merged = dict(rb)
    if loc:
        merged["location"] = loc
    return _provinces_represented(merged)


def _hard_exclusion_target_too_short(target: str) -> bool:
    """Skip ambiguous short tokens unless they are bundle ids or known regions."""
    if _RB_ID_RE.match(target):
        return False
    if resolve_province(target) or resolve_macro_region(target):
        return False
    return len(target) < 3


def _hard_exclusion_matches_hypothesis(target: str, hyp: Dict[str, Any]) -> bool:
    """Match hard_exclusion target to hypothesis by exact id/country or canonical province/macro."""
    rb = hyp.get("region_bundle") if isinstance(hyp.get("region_bundle"), dict) else {}
    rid = str(rb.get("id") or hyp.get("id") or "").lower()
    loc = hyp.get("location") if isinstance(hyp.get("location"), dict) else {}
    country = _normalize_token(rb.get("country") or loc.get("country"))
    state_name = _normalize_token(loc.get("state"))

    if rid and target == rid:
        return True

    if country and target == country:
        return True

    if state_name and target == state_name:
        return True

    target_prov = resolve_province(target)
    hyp_prov = resolve_province(loc.get("state") or "")
    if target_prov and hyp_prov and target_prov == hyp_prov:
        return True

    hyp_provs = _hypothesis_provinces(hyp)
    if target_prov and target_prov.lower() in hyp_provs:
        return True

    target_macro = resolve_macro_region(target)
    if target_macro:
        macro_provs = {p.lower() for p in provinces_of_macro_region(target_macro)}
        if hyp_provs & macro_provs:
            return True

    return False


def apply_hard_exclusions_to_hypotheses(
    hypotheses: List[Dict[str, Any]],
    exclusions: List[Dict[str, Any]],
) -> int:
    """Mark hypotheses rejected when hard_exclusion target matches id/country/state."""
    if not hypotheses or not exclusions:
        return 0
    rejected = 0
    for exc in exclusions:
        if not isinstance(exc, dict) or not hard_exclusion_is_actionable(exc):
            continue
        target = _normalize_token(exc.get("target") or exc.get("target_candidate"))
        if not target or target in CONSTRAINT_SCOPE_COUNTRIES or target == _constraint.DEFAULT_COUNTRY:
            continue
        if _hard_exclusion_target_too_short(target):
            continue
        for hyp in hypotheses:
            if hyp.get("status") == "rejected":
                continue
            if _hard_exclusion_matches_hypothesis(target, hyp):
                hyp["status"] = "rejected"
                rejected += 1
    return rejected


def _rival_to_bundle(rival: Dict[str, Any], index: int) -> Dict[str, Any]:
    proposed = rival.get("proposed_region") or {}
    country = proposed.get("country") or "Unknown"
    admin_chain = proposed.get("admin_chain") or []
    reasoning = rival.get("reasoning") or (
        "Proposed by independent slice analysis as alternative to bootstrap bundles"
    )
    return {
        "id": rival.get("id") or f"rival_{index}",
        "granularity": proposed.get("granularity") or _max_admin_level(admin_chain),
        "country": country,
        "admin_chain": admin_chain or [{"level": "L1", "name": country}],
        "bbox": None,
        "confidence_band": "medium",
        "exclusions": rival.get("conflicts_with") or [],
        "anchor_clues": [
            f"Rival hypothesis: triggered by slice clues {rival.get('triggered_by_clues', [])}"
        ],
        "reason": {
            "summary": str(reasoning)[:200],
            "evidence_list": ["Independent slice analysis"],
            "implicit_reasoning_dimensions": ["slice_rival_proposal"],
            "geo_chain_of_reasoning": [
                "Slice analysis identified different region",
                f"Proposed: {country}",
            ],
        },
        "gps": {"lat": None, "lon": None},
        "is_rival": True,
        "source": "slice_round_0",
    }


def integrate_slice_rivals(
    hypotheses: List[Dict[str, Any]], rivals: List[Dict[str, Any]]
) -> Tuple[int, int]:
    """
    Apply rival contradictions then append rival hypotheses.

    Returns (contradictions_added, rivals_added).
    """
    if not rivals:
        return 0, 0

    contradictions_added = 0
    for rival in rivals:
        if not isinstance(rival, dict):
            continue
        for target_id in rival.get("conflicts_with") or []:
            for hyp in hypotheses:
                rb = hyp.get("region_bundle") if isinstance(hyp.get("region_bundle"), dict) else {}
                hyp_id = rb.get("id") or hyp.get("id")
                if hyp_id and str(target_id).strip().lower() == str(hyp_id).lower():
                    hyp["contradicting_evidence"].append(
                        {
                            "segment_id": "rival_analysis",
                            "observation": (
                                f"Rival hypothesis {rival.get('id')} proposes conflicting region"
                            ),
                            "evidence_type": "rival_contradiction",
                            "strength": "medium",
                            "alternative_explanations": [str(rival.get("reasoning", ""))[:100]],
                            "reasoning": (
                                "Independent slice analysis suggests alternative: "
                                f"{(rival.get('proposed_region') or {}).get('country', 'Unknown')}"
                            ),
                        }
                    )
                    contradictions_added += 1

    added = 0
    for i, rival in enumerate(rivals):
        if not isinstance(rival, dict) or not (rival.get("triggered_by_clues") or []):
            continue
        hyp = bundle_to_hypothesis(_rival_to_bundle(rival, i), len(hypotheses) + added)
        hyp["phase"] = "bootstrap"
        hyp["is_rival"] = True
        hyp["status"] = "open"
        hypotheses.append(hyp)
        added += 1

    return contradictions_added, added


@dataclass
class ParsedBootstrapResult:
    """Unified parse output for Geo bootstrap (round 0) LLM responses."""

    parsed: Dict[str, Any] = field(default_factory=dict)
    region_bundles: List[Dict[str, Any]] = field(default_factory=list)
    hypotheses: List[Dict[str, Any]] = field(default_factory=list)
    bootstrap_observations: List[Dict[str, Any]] = field(default_factory=list)
    source: str = "empty"  # region_bundles | salvaged | legacy_candidates | empty


def _enrich_manual_parsed_dict(parsed: Dict[str, Any], analysis_text: str) -> Dict[str, Any]:
    """Attach synthesis_summary / eliminated_region_ids when salvage succeeds."""
    if not parsed.get("region_bundles"):
        return parsed
    synth_match = re.search(r'"synthesis_summary"\s*:\s*"([^"]+)"', analysis_text)
    if synth_match:
        parsed["synthesis_summary"] = synth_match.group(1)
    eliminated_match = re.search(
        r'"eliminated_region_ids"\s*:\s*\[(.*?)\]', analysis_text, re.DOTALL
    )
    if eliminated_match:
        eliminated_ids = re.findall(r'"([^"]+)"', eliminated_match.group(1))
        if eliminated_ids:
            parsed["eliminated_region_ids"] = eliminated_ids
    return parsed


def _parsed_dict_from_text(analysis_text: str) -> Dict[str, Any]:
    json_str = extract_json_from_text(analysis_text)
    if json_str:
        parsed = safe_json_loads(json_str, attempt_repair=True)
        if isinstance(parsed, dict):
            return parsed
    bundles = extract_region_bundles_from_text(analysis_text)
    if bundles:
        return _enrich_manual_parsed_dict({"region_bundles": bundles}, analysis_text)
    return {}


def candidates_to_hypotheses(data: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    """Convert legacy candidates/regions/locations lists to hypothesis dicts."""
    hypotheses: List[Dict[str, Any]] = []
    for item in data:
        if not isinstance(item, dict):
            continue

        location = item.get("location", {})
        if not isinstance(location, dict):
            location = {}

        if not location.get("country") and item.get("country"):
            location["country"] = item.get("country")
        if not location.get("city") and item.get("city"):
            location["city"] = item.get("city")
        if not location.get("state") and item.get("state"):
            location["state"] = item.get("state")

        reason = item.get("reason", {})
        if not isinstance(reason, dict):
            reason = item.get("initial_reasoning", {})
            if not isinstance(reason, dict):
                reason = {}

        initial_reasoning = {
            "summary": reason.get("summary", item.get("reasoning", "")),
            "evidence_list": reason.get("evidence_list", []),
            "implicit_reasoning_dimensions": reason.get(
                "implicit_reasoning_dimensions", []
            ),
            "geo_chain_of_reasoning": reason.get("geo_chain_of_reasoning", []),
        }

        gps = item.get("gps", {})
        if not isinstance(gps, dict):
            gps = {}
        lat = gps.get("lat") if gps.get("lat") is not None else gps.get("latitude")
        lon = gps.get("lon") if gps.get("lon") is not None else gps.get("longitude")

        hypotheses.append(
            {
                "location": location,
                "gps": {"lat": lat, "lon": lon},
                "initial_reasoning": initial_reasoning,
                "confidence": item.get("confidence", 0.5),
                "confidence_band": item.get("confidence_band", "medium"),
                "supporting_evidence": [],
                "contradicting_evidence": [],
                "status": "open",
                "phase": "bootstrap",
                "region_bundle": item if "id" in item else None,
            }
        )

    return hypotheses



def _extract_bootstrap_observations(parsed: Dict[str, Any]) -> List[Dict[str, Any]]:
    """Extract and validate bootstrap_observations from parsed bootstrap JSON.

    Each entry in the returned list is a dict with:
      id, dimension, observation, strength, reasoning,
      supports (list of bundle ids), contradicts (list of bundle ids),
      alternative_explanations.
    """
    raw = parsed.get("bootstrap_observations")
    if not isinstance(raw, list):
        return []
    result: List[Dict[str, Any]] = []
    for item in raw:
        if not isinstance(item, dict):
            continue
        observation = str(item.get("observation") or "").strip()
        if not observation:
            continue
        result.append({
            "id": str(item.get("id") or f"so_{len(result)}"),
            "dimension": str(item.get("dimension") or "other").strip(),
            "observation": observation,
            "strength": str(item.get("strength") or "weak").strip().lower(),
            "reasoning": str(item.get("reasoning") or "").strip(),
            "supports": [str(x) for x in (item.get("supports") or []) if x],
            "contradicts": [str(x) for x in (item.get("contradicts") or []) if x],
            "alternative_explanations": [
                str(x) for x in (item.get("alternative_explanations") or []) if x
            ],
        })
    return result


def parse_geo_bootstrap_response(analysis_text: str) -> ParsedBootstrapResult:
    """
    Single entry point for Geo bootstrap JSON: region_bundles, salvage, legacy keys.
    """
    text = (analysis_text or "").strip()
    if not text:
        return ParsedBootstrapResult()

    parsed = _parsed_dict_from_text(text)
    bundles = parsed.get("region_bundles") if isinstance(parsed, dict) else None
    source = "region_bundles"

    if not (isinstance(bundles, list) and bundles):
        salvaged = extract_region_bundles_from_text(text)
        if salvaged:
            parsed = _enrich_manual_parsed_dict(
                {**(parsed if isinstance(parsed, dict) else {}), "region_bundles": salvaged},
                text,
            )
            bundles = salvaged
            source = "salvaged"

    if isinstance(bundles, list) and bundles:
        bootstrap_obs = _extract_bootstrap_observations(parsed if isinstance(parsed, dict) else {})
        return ParsedBootstrapResult(
            parsed=parsed if isinstance(parsed, dict) else {},
            region_bundles=bundles,
            hypotheses=bundles_to_hypotheses(bundles),
            bootstrap_observations=bootstrap_obs,
            source=source,
        )

    if isinstance(parsed, dict):
        for key in ("regions", "candidates", "locations"):
            items = parsed.get(key)
            if isinstance(items, list) and items:
                hyps = candidates_to_hypotheses(items)
                if hyps:
                    return ParsedBootstrapResult(
                        parsed=parsed,
                        region_bundles=[],
                        hypotheses=hyps,
                        bootstrap_observations=[],
                        source="legacy_candidates",
                    )

    return ParsedBootstrapResult(
        parsed=parsed if isinstance(parsed, dict) else {},
        region_bundles=[],
        hypotheses=[],
        bootstrap_observations=[],
        source="empty",
    )


@dataclass
class GeoBootstrapResponse(ParsedBootstrapResult):
    """Backward-compatible alias for older call sites."""


def inferred_regions_to_hypotheses(inferred_regions: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    """Convert list of inferred regions to hypotheses."""
    return bundles_to_hypotheses(inferred_regions)


def parse_geo_bootstrap_response_legacy(analysis_text: str) -> GeoBootstrapResponse:
    """Deprecated compatibility wrapper.

    Keep this name around for any stale external imports, but delegate to the
    single canonical parser above so Geo r0 behavior stays consistent.
    """
    parsed = parse_geo_bootstrap_response(analysis_text)
    return GeoBootstrapResponse(
        parsed=parsed.parsed,
        region_bundles=parsed.region_bundles,
        hypotheses=parsed.hypotheses,
        source=parsed.source,
    )


def score_evidence_item(item: Dict[str, Any], mode: str = "hypothesis") -> float:
    """Calculate a weighted evidence score for a hypothesis or candidate."""
    if not isinstance(item, dict):
        return 0.0
    
    score = float(item.get("confidence") or 0.5)
    
    supporting = item.get("supporting_evidence") or []
    if isinstance(supporting, list):
        for ev in supporting:
            if not isinstance(ev, dict):
                score += 0.15
                continue
            strength = str(ev.get("strength") or "").strip().lower()
            if strength == "strong":
                score += 0.3
            elif strength == "medium":
                score += 0.15
            else:
                score += 0.05
                
    contradicting = item.get("contradicting_evidence") or []
    if isinstance(contradicting, list):
        for ev in contradicting:
            if not isinstance(ev, dict):
                score -= 0.15
                continue
            strength = str(ev.get("strength") or "").strip().lower()
            if strength == "strong":
                score -= 0.3
            elif strength == "medium":
                score -= 0.15
            else:
                score -= 0.05
                
    return score
