"""Canonical Observation schema helpers.

This module centralizes normalization so every Observation node written into the
CSG uses the same top-level field vocabulary and carries a minimally uniform
`content` envelope.

Paper mapping:
  - Sec. 3.1 observation taxonomy and Sec. 3.2 atomic observations.
  - Normalization preserves one clue, one semantic category, and one geographic
    constraint per record so support/refutation can be audited independently.
"""

from __future__ import annotations

from typing import Any, Dict, Optional


# These controlled vocabularies keep observation semantics stable across
# visual extraction, external grounding, and bootstrap initialization.
OBS_LAYERS = {"raw_visual", "grounded_lookup", "regional_scope"}
OBS_STAGES = {"slice", "geo_grounding", "geo_bootstrap", "legacy"}
CONFIDENCE_LEVELS = {"LOW", "MEDIUM", "HIGH"}
OBS_CONTENT_KINDS = {
    "slice_clue",
    "grounded_fact",
    "bootstrap_anchor_clue",
    "bootstrap_region_summary",
    "bootstrap_meta",
    "candidate_evidence",
    "legacy_observation",
}


def _first_text(*values: Any) -> str:
    for value in values:
        if value is None:
            continue
        text = str(value).strip()
        if text:
            return text
    return ""


def _normalize_token(value: Any, default: str) -> str:
    text = _first_text(value)
    if not text:
        return default
    return text.strip().lower().replace(" ", "_").replace("-", "_")


def normalize_obs_layer(value: Any) -> str:
    """Map provider or legacy labels to one canonical observation layer."""
    text = _normalize_token(value, "raw_visual")
    aliases = {
        "obs": "raw_visual",
        "observation": "raw_visual",
        "visual": "raw_visual",
        "raw": "raw_visual",
        "raw_visual": "raw_visual",
        "grounded": "grounded_lookup",
        "grounding": "grounded_lookup",
        "grounded_lookup": "grounded_lookup",
        "lookup": "grounded_lookup",
        "regional": "regional_scope",
        "region_scope": "regional_scope",
        "regional_scope": "regional_scope",
        "bootstrap": "regional_scope",
    }
    normalized = aliases.get(text, text)
    return normalized if normalized in OBS_LAYERS else "raw_visual"


def normalize_obs_stage(value: Any, *, obs_layer: str = "raw_visual") -> str:
    """Map provider labels to the stage that produced an observation."""
    text = _normalize_token(value, "")
    aliases = {
        "slice": "slice",
        "vision": "slice",
        "visual": "slice",
        "geo_grounding": "geo_grounding",
        "grounded_lookup": "geo_grounding",
        "grounding": "geo_grounding",
        "geo_bootstrap": "geo_bootstrap",
        "bootstrap": "geo_bootstrap",
        "legacy": "legacy",
    }
    normalized = aliases.get(text, text)
    if normalized in OBS_STAGES:
        return normalized
    if obs_layer == "grounded_lookup":
        return "geo_grounding"
    if obs_layer == "regional_scope":
        return "geo_bootstrap"
    return "slice"


def normalize_confidence_level(value: Any) -> str:
    """Normalize confidence aliases to LOW, MEDIUM, or HIGH."""
    text = _first_text(value).upper()
    aliases = {
        "WEAK": "LOW",
        "LOW": "LOW",
        "MEDIUM_LOW": "MEDIUM",
        "MEDIUM": "MEDIUM",
        "MEDIUM_HIGH": "MEDIUM",
        "STRONG": "HIGH",
        "HIGH": "HIGH",
    }
    normalized = aliases.get(text, text)
    return normalized if normalized in CONFIDENCE_LEVELS else "MEDIUM"


def normalize_content_kind(
    value: Any,
    *,
    obs_stage: str,
    obs_layer: str,
) -> tuple[str, str]:
    """Return a canonical content kind and the original unrecognized label."""
    raw = _normalize_token(value, "")
    aliases = {
        "slice_clue": "slice_clue",
        "observation": "slice_clue",
        "visual_observation": "slice_clue",
        "grounded_fact": "grounded_fact",
        "poi_anchor": "grounded_fact",
        "bootstrap_anchor_clue": "bootstrap_anchor_clue",
        "anchor_clue": "bootstrap_anchor_clue",
        "bootstrap_region_summary": "bootstrap_region_summary",
        "bundle_reason": "bootstrap_region_summary",
        "synthesis_summary": "bootstrap_region_summary",
        "bootstrap_meta": "bootstrap_meta",
        "excluded_region": "bootstrap_meta",
        "search_bbox": "bootstrap_meta",
        "candidate_evidence": "candidate_evidence",
        "candidate_evidence_fallback": "candidate_evidence",
        "legacy_observation": "legacy_observation",
    }
    if raw:
        normalized = aliases.get(raw, raw)
        if normalized in OBS_CONTENT_KINDS:
            return normalized, raw
    if obs_stage == "slice":
        return "slice_clue", raw
    if obs_stage == "geo_grounding":
        return "grounded_fact", raw
    if obs_stage == "geo_bootstrap":
        return "bootstrap_region_summary", raw
    if obs_stage == "legacy":
        return "legacy_observation", raw
    if obs_layer == "grounded_lookup":
        return "grounded_fact", raw
    if obs_layer == "regional_scope":
        return "bootstrap_region_summary", raw
    return "slice_clue", raw


def normalize_observation_payload(
    *,
    observation_id: str,
    content: Optional[Dict[str, Any]] = None,
    confidence_level: Any = "MEDIUM",
    tool_name: Any = "",
    source_slice_id: Optional[str] = None,
    semantics: Any = "",
    cue_type: Any = "other",
    geographic_scope: Any = "",
    reasoning: Any = "",
    obs_layer: Any = "raw_visual",
    obs_stage: Any = "slice",
) -> Dict[str, Any]:
    """Build the canonical Observation record stored by the CSG.

    Paper mapping:
      - Sec. 3.1-3.2: preserve one atomic clue, its cue category, and its
        geographic scope so relations can be audited independently.

    The returned dictionary contains both normalized top-level fields and a
    normalized ``content`` envelope for serialization compatibility.
    """
    raw_content = dict(content or {})
    normalized_semantics = _first_text(
        semantics,
        raw_content.get("text"),
        raw_content.get("observation"),
        raw_content.get("semantics"),
        raw_content.get("raw"),
    )
    normalized_tool_name = _first_text(
        tool_name,
        raw_content.get("source_tool"),
        raw_content.get("tool_name"),
    )
    normalized_cue_type = _normalize_token(
        _first_text(
            cue_type,
            raw_content.get("cue_type"),
            raw_content.get("evidence_type"),
            raw_content.get("dimension"),
            raw_content.get("type"),
        ),
        "other",
    )
    normalized_obs_layer = normalize_obs_layer(
        _first_text(obs_layer, raw_content.get("obs_layer"), raw_content.get("obs_kind"))
    )
    normalized_obs_stage = normalize_obs_stage(
        _first_text(obs_stage, raw_content.get("obs_stage")),
        obs_layer=normalized_obs_layer,
    )
    normalized_reasoning = _first_text(reasoning, raw_content.get("reasoning"))
    normalized_scope = _first_text(geographic_scope, raw_content.get("geographic_scope"))
    normalized_confidence = normalize_confidence_level(
        _first_text(
            confidence_level,
            raw_content.get("confidence_level"),
            raw_content.get("confidence_band"),
        )
    )
    normalized_source_slice_id = _first_text(source_slice_id, raw_content.get("source_slice_id")) or None

    normalized_content = dict(raw_content)
    normalized_kind, raw_kind = normalize_content_kind(
        normalized_content.get("kind"),
        obs_stage=normalized_obs_stage,
        obs_layer=normalized_obs_layer,
    )
    normalized_content["kind"] = normalized_kind
    if raw_kind and raw_kind != normalized_kind:
        normalized_content["kind_detail"] = raw_kind
    normalized_content["text"] = normalized_semantics
    normalized_content["cue_type"] = normalized_cue_type
    normalized_content["obs_layer"] = normalized_obs_layer
    normalized_content["obs_stage"] = normalized_obs_stage
    if normalized_tool_name:
        normalized_content["source_tool"] = normalized_tool_name
    if normalized_source_slice_id:
        normalized_content["source_slice_id"] = normalized_source_slice_id
    if normalized_reasoning and not normalized_content.get("reasoning"):
        normalized_content["reasoning"] = normalized_reasoning
    if normalized_scope and not normalized_content.get("geographic_scope"):
        normalized_content["geographic_scope"] = normalized_scope

    return {
        "observation_id": observation_id,
        "content": normalized_content,
        "confidence_level": normalized_confidence,
        "tool_name": normalized_tool_name,
        "source_slice_id": normalized_source_slice_id,
        "semantics": normalized_semantics,
        "cue_type": normalized_cue_type,
        "geographic_scope": normalized_scope,
        "reasoning": normalized_reasoning,
        "obs_layer": normalized_obs_layer,
        "obs_stage": normalized_obs_stage,
    }
