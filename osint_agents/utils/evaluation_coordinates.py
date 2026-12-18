"""Post-inference coordinate conversion for text-only ablation outputs.

This module is intentionally imported by the benchmark evaluator, never by the
reasoning coordinator.  That separation prevents geocoding results from feeding
back into candidate generation, CSG updates, open-issue routing, or validation.
"""

from __future__ import annotations

from typing import Any, Dict, Optional

from osint_agents.tools.commercial_map_tools import amap_geocode

# Optional coordinate conversion supplied by the constraint module.
try:
    from osint_agents import constraint
    gcj02_to_wgs84 = constraint.gcj02_to_wgs84
except ImportError:
    def gcj02_to_wgs84(lng, lat):
        return lng, lat


_LOCATION_FIELDS = ("state", "city", "county", "township", "street")


def build_evaluation_geocode_query(location: Dict[str, Any]) -> str:
    """Build one deterministic fine-to-coarse address string."""
    if not isinstance(location, dict):
        return ""
    parts = []
    for field in _LOCATION_FIELDS:
        value = location.get(field)
        if isinstance(value, str) and value.strip():
            normalized = value.strip()
            if normalized not in parts:
                parts.append(normalized)
    return " ".join(parts)


def geocode_location_for_evaluation(
    location: Dict[str, Any],
) -> Optional[Dict[str, Any]]:
    """Resolve final text once with AMap and normalize GCJ-02 to WGS84."""
    query = build_evaluation_geocode_query(location)
    if not query:
        return None
    response = amap_geocode(query)
    if not response or not response.get("success") or not response.get("results"):
        return None
    first = response["results"][0]
    raw_lat = first.get("latitude")
    raw_lon = first.get("longitude")
    if raw_lat is None or raw_lon is None:
        return None
    wgs_lon, wgs_lat = gcj02_to_wgs84(float(raw_lon), float(raw_lat))
    return {
        "lat": float(wgs_lat),
        "lon": float(wgs_lon),
        "provider": "amap",
        "query": query,
        "source_coordinate_system": "GCJ-02",
        "output_coordinate_system": "WGS84",
    }


def apply_evaluation_coordinates(result: Dict[str, Any]) -> Optional[Dict[str, Any]]:
    """Attach evaluation-only coordinates after the reasoning workflow ended."""
    metadata = result.get("metadata") or {}
    if metadata.get("external_tools_mode") != "disabled":
        return None
    final_location = (result.get("results") or {}).get("final_location") or {}
    location = final_location.get("location") or {}
    resolved = geocode_location_for_evaluation(location)
    conversion_meta = {
        "stage": "post_inference_evaluation",
        "reasoning_visible": False,
        "provider": "amap",
        "query": build_evaluation_geocode_query(location),
        "success": bool(resolved),
        "source_coordinate_system": "GCJ-02",
        "output_coordinate_system": "WGS84",
    }
    metadata["evaluation_coordinate_conversion"] = conversion_meta
    result["metadata"] = metadata
    if not resolved:
        return None
    gps = {"lat": resolved["lat"], "lon": resolved["lon"]}
    final_location["gps"] = gps
    final_location["gps_source"] = "post_inference_evaluation"
    return gps
