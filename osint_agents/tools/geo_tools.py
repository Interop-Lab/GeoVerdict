import math
import os
import random
import re
import time
from typing import Any, Dict, List, Optional, Tuple

import requests
from geopy.exc import GeocoderServiceError, GeocoderTimedOut
from geopy.geocoders import Nominatim

DEFAULT_USER_AGENT = "osint_geolocation_agent/1.0"
NOMINATIM_SEARCH_URL = "https://nominatim.openstreetmap.org/search"
_DEFAULT_OVERPASS_ENDPOINTS = [
    "https://overpass-api.de/api/interpreter",
    "https://overpass.kumi.systems/api/interpreter",
    "https://overpass.nchc.org.tw/api/interpreter",
]
TAGINFO_SEARCH_URL = "https://taginfo.openstreetmap.org/api/4/search/by_keyword"


def reverse_geocode(
    latitude: float, longitude: float, language: str = "en"
) -> Dict[str, Optional[str]]:
    """Reverse geocode helper."""
    if not (-90 <= latitude <= 90):
        return {
            "country": None,
            "city": None,
            "state": None,
            "county": None,
            "address": None,
            "latitude": latitude,
            "longitude": longitude,
            "success": False,
            "error": f"Invalid latitude: {latitude}. Must be between -90 and 90.",
        }

    if not (-180 <= longitude <= 180):
        return {
            "country": None,
            "city": None,
            "state": None,
            "county": None,
            "address": None,
            "latitude": latitude,
            "longitude": longitude,
            "success": False,
            "error": f"Invalid longitude: {longitude}. Must be between -180 and 180.",
        }

    result = {
        "country": None,
        "city": None,
        "state": None,
        "county": None,
        "street": None,
        "road": None,
        "address": None,
        "latitude": latitude,
        "longitude": longitude,
        "success": False,
        "error": None,
    }

    try:
        geolocator = Nominatim(user_agent=DEFAULT_USER_AGENT, timeout=10)

        location = geolocator.reverse(
            (latitude, longitude), language=language, exactly_one=True
        )

        if location:
            address = location.raw.get("address", {})

            result["country"] = (
                address.get("country") or address.get("country_code", "").upper()
            )

            result["city"] = (
                address.get("city")
                or address.get("town")
                or address.get("village")
                or address.get("municipality")
                or address.get("city_district")
            )

            result["state"] = (
                address.get("state") or address.get("region") or address.get("province")
            )

            result["county"] = address.get("county") or address.get("district")

            result["street"] = (
                address.get("road")
                or address.get("street")
                or address.get("pedestrian")
                or address.get("path")
                or address.get("residential")
            )
            result["road"] = address.get("road")

            result["address"] = location.address
            result["success"] = True
        else:
            result["error"] = "No location found for the given coordinates"

    except GeocoderTimedOut:
        result["error"] = "Geocoding service timed out. Please try again later."
    except GeocoderServiceError as e:
        result["error"] = f"Geocoding service error: {str(e)}"
    except Exception as e:
        result["error"] = f"Unexpected error: {str(e)}"

    return result


def _request_json(
    method: str,
    url: str,
    *,
    timeout: int = 20,
    params: Optional[Dict[str, Any]] = None,
    data: Optional[Dict[str, Any]] = None,
) -> Any:
    response = requests.request(
        method=method,
        url=url,
        params=params,
        data=data,
        timeout=timeout,
        headers={"User-Agent": DEFAULT_USER_AGENT, "Accept": "application/json"},
    )
    response.raise_for_status()
    return response.json()


def _overpass_endpoints() -> List[str]:
    """Overpass endpoints helper."""
    urls_env = os.getenv("OSINT_OVERPASS_API_URLS", "").strip()
    if urls_env:
        urls = [u.strip() for u in urls_env.split(",") if u.strip()]
        if urls:
            return urls
    one = os.getenv("OSINT_OVERPASS_API_URL", "").strip()
    if one:
        return [one]
    return list(_DEFAULT_OVERPASS_ENDPOINTS)


def _is_retryable_overpass_http(status_code: int) -> bool:
    return status_code in {429, 502, 503, 504}


def _sleep_backoff(attempt: int) -> None:
    base = min(0.6 * (2**attempt), 6.0)
    time.sleep(base + random.random() * 0.2)


def _parse_country_codes(country_codes: Optional[str]) -> Optional[str]:
    if not country_codes:
        return None
    parts = [
        part.strip().lower()
        for part in country_codes.split(",")
        if part and part.strip()
    ]
    return ",".join(parts) if parts else None


def _parse_tag_filters(tag_filters: str) -> List[Tuple[str, Optional[str]]]:
    if not isinstance(tag_filters, str) or not tag_filters.strip():
        raise ValueError(
            "tag_filters must be a non-empty string like 'amenity=bank;railway=station'."
        )

    filters: List[Tuple[str, Optional[str]]] = []
    for raw_filter in tag_filters.split(";"):
        item = raw_filter.strip()
        if not item:
            continue
        if "=" in item:
            key, value = item.split("=", 1)
            key = key.strip()
            value = value.strip()
            if not key or not value:
                raise ValueError(f"Invalid tag filter: '{item}'")
            filters.append((key, value))
        else:
            filters.append((item, None))

    if not filters:
        raise ValueError("No valid tag filters found.")
    return filters


def _build_overpass_union(filters: List[Tuple[str, Optional[str]]], selector: str) -> str:
    statements = []
    for key, value in filters:
        if value is None:
            statements.append(f'nwr["{key}"]{selector};')
        else:
            statements.append(f'nwr["{key}"="{value}"]{selector};')
    return "\n".join(statements)


def _parse_bounding_box(bounding_box: Any) -> Tuple[float, float, float, float]:
    """Parse bounding box helper."""
    if isinstance(bounding_box, str):
        parts = [part.strip() for part in bounding_box.split(",")]
    elif isinstance(bounding_box, (list, tuple)):
        parts = list(bounding_box)
    else:
        raise ValueError(
            "bounding_box must be a string 'south,west,north,east' or a list/tuple of four values."
        )

    if len(parts) != 4:
        raise ValueError("bounding_box must contain four values: south,west,north,east")

    south, west, north, east = [float(part) for part in parts]
    if south > north:
        raise ValueError("Invalid bounding_box: south cannot be greater than north.")
    if west > east:
        raise ValueError("Invalid bounding_box: west cannot be greater than east.")
    return south, west, north, east


def _parse_nominatim_bounding_box(bounding_box: Any) -> Tuple[float, float, float, float]:
    """Parse nominatim bounding box helper."""
    if isinstance(bounding_box, str):
        parts = [part.strip() for part in bounding_box.split(",")]
    elif isinstance(bounding_box, (list, tuple)):
        parts = list(bounding_box)
    else:
        raise ValueError("bounding_box must be a list/tuple of four values or a comma string.")

    if len(parts) != 4:
        raise ValueError("Nominatim boundingbox must contain four values.")

    south, north, west, east = [float(part) for part in parts]
    if south > north:
        raise ValueError("Invalid Nominatim bounding_box: south cannot be greater than north.")
    if west > east:
        raise ValueError("Invalid Nominatim bounding_box: west cannot be greater than east.")
    return south, west, north, east


def _osm_to_overpass_area_id(osm_type: Optional[str], osm_id: Optional[Any]) -> Optional[int]:
    """Osm to overpass area id helper."""
    if osm_id is None:
        return None
    try:
        oid = int(osm_id)
    except (TypeError, ValueError):
        return None

    t = (osm_type or "").strip().lower()
    if t in {"relation", "r"}:
        return 3600000000 + oid
    if t in {"way", "w"}:
        return 2400000000 + oid
    if t in {"node", "n"}:
        return 2000000000 + oid
    return None


def _extract_element_coordinates(element: Dict[str, Any]) -> Tuple[Optional[float], Optional[float]]:
    if "lat" in element and "lon" in element:
        return element.get("lat"), element.get("lon")
    center = element.get("center")
    if isinstance(center, dict):
        return center.get("lat"), center.get("lon")
    return None, None


def _format_overpass_element(element: Dict[str, Any]) -> Dict[str, Any]:
    lat, lon = _extract_element_coordinates(element)
    tags = element.get("tags", {}) if isinstance(element.get("tags"), dict) else {}
    return {
        "osm_type": element.get("type"),
        "osm_id": element.get("id"),
        "name": tags.get("name"),
        "latitude": lat,
        "longitude": lon,
        "tags": tags,
    }


def _haversine_distance_m(
    lat1: Optional[float],
    lon1: Optional[float],
    lat2: Optional[float],
    lon2: Optional[float],
) -> Optional[float]:
    if None in {lat1, lon1, lat2, lon2}:
        return None

    earth_radius_m = 6371000.0
    phi1 = math.radians(float(lat1))
    phi2 = math.radians(float(lat2))
    delta_phi = math.radians(float(lat2) - float(lat1))
    delta_lambda = math.radians(float(lon2) - float(lon1))

    a = (
        math.sin(delta_phi / 2) ** 2
        + math.cos(phi1) * math.cos(phi2) * math.sin(delta_lambda / 2) ** 2
    )
    c = 2 * math.atan2(math.sqrt(a), math.sqrt(1 - a))
    return earth_radius_m * c


def forward_geocode(
    query: str,
    limit: int = 5,
    language: str = "en",
    country_codes: Optional[str] = None,
) -> Dict[str, Any]:
    """Forward geocode helper."""
    result: Dict[str, Any] = {
        "query": query,
        "count": 0,
        "results": [],
        "success": False,
        "error": None,
    }

    if not isinstance(query, str) or not query.strip():
        result["error"] = "query must be a non-empty string."
        return result

    try:
        params = {
            "q": query.strip(),
            "format": "jsonv2",
            "addressdetails": 1,
            "namedetails": 1,
            "limit": max(1, min(int(limit), 50)),
            "accept-language": language,
        }
        parsed_country_codes = _parse_country_codes(country_codes)
        if parsed_country_codes:
            params["countrycodes"] = parsed_country_codes

        payload = _request_json("GET", NOMINATIM_SEARCH_URL, params=params)
        rows = payload if isinstance(payload, list) else []
        results: List[Dict[str, Any]] = []
        for item in rows:
            if not isinstance(item, dict):
                continue
            results.append(
                {
                    "display_name": item.get("display_name"),
                    "latitude": float(item["lat"]) if item.get("lat") else None,
                    "longitude": float(item["lon"]) if item.get("lon") else None,
                    "osm_type": item.get("osm_type"),
                    "osm_id": item.get("osm_id"),
                    "class": item.get("class"),
                    "type": item.get("type"),
                    "importance": item.get("importance"),
                    "boundingbox": item.get("boundingbox"),
                    "address": item.get("address", {}),
                    "namedetails": item.get("namedetails", {}),
                }
            )

        result["results"] = results
        result["count"] = len(results)
        result["success"] = True
        return result
    except requests.exceptions.Timeout:
        result["error"] = "Nominatim request timed out."
    except requests.exceptions.RequestException as exc:
        result["error"] = f"Nominatim request failed: {exc}"
    except Exception as exc:
        result["error"] = f"Unexpected error: {exc}"
    return result


def search_osm_taginfo(keyword: str, limit: int = 10) -> Dict[str, Any]:
    """Search osm taginfo helper."""
    result: Dict[str, Any] = {
        "keyword": keyword,
        "count": 0,
        "results": [],
        "success": False,
        "error": None,
    }

    if not isinstance(keyword, str) or not keyword.strip():
        result["error"] = "keyword must be a non-empty string."
        return result

    try:
        payload = _request_json(
            "GET",
            TAGINFO_SEARCH_URL,
            params={
                "query": keyword.strip(),
                "page": 1,
                "rp": max(1, min(int(limit), 50)),
            },
        )
        rows = payload.get("data", []) if isinstance(payload, dict) else []
        suggestions: List[Dict[str, Any]] = []
        for item in rows:
            if not isinstance(item, dict):
                continue
            suggestions.append(
                {
                    "key": item.get("key"),
                    "value": item.get("value"),
                    "count_all": item.get("count_all"),
                    "description": item.get("description"),
                    "in_wiki": item.get("in_wiki"),
                }
            )
        result["results"] = suggestions
        result["count"] = len(suggestions)
        result["success"] = True
        return result
    except requests.exceptions.Timeout:
        result["error"] = "Taginfo request timed out."
    except requests.exceptions.RequestException as exc:
        result["error"] = f"Taginfo request failed: {exc}"
    except Exception as exc:
        result["error"] = f"Unexpected error: {exc}"
    return result


def overpass_query(
    overpass_ql: str,
    timeout: int = 25,
    limit: int = 50,
) -> Dict[str, Any]:
    """Overpass query helper."""
    result: Dict[str, Any] = {
        "query": overpass_ql,
        "count": 0,
        "elements": [],
        "success": False,
        "error": None,
    }

    if not isinstance(overpass_ql, str) or not overpass_ql.strip():
        result["error"] = "overpass_ql must be a non-empty string."
        return result

    try:
        endpoints = _overpass_endpoints()
        last_error: Optional[str] = None
        payload: Dict[str, Any] | None = None

        max_endpoint_retries = 2
        req_timeout = max(5, min(int(timeout), 120))

        for endpoint in endpoints:
            for attempt in range(max_endpoint_retries):
                try:
                    resp = requests.post(
                        endpoint,
                        data={"data": overpass_ql.strip()},
                        timeout=req_timeout,
                        headers={
                            "User-Agent": DEFAULT_USER_AGENT,
                            "Accept": "application/json",
                        },
                    )
                    if _is_retryable_overpass_http(resp.status_code):
                        last_error = f"{resp.status_code} from {endpoint}"
                        _sleep_backoff(attempt)
                        continue
                    resp.raise_for_status()
                    payload = resp.json()
                    result["endpoint"] = endpoint
                    break
                except requests.exceptions.Timeout:
                    last_error = f"timeout from {endpoint}"
                    _sleep_backoff(attempt)
                except requests.exceptions.RequestException as exc:
                    status = getattr(getattr(exc, "response", None), "status_code", None)
                    if isinstance(status, int) and _is_retryable_overpass_http(status):
                        last_error = f"{status} from {endpoint}"
                        _sleep_backoff(attempt)
                        continue
                    last_error = f"request error from {endpoint}: {exc}"
                    break
            if payload is not None:
                break

        if payload is None:
            result["error"] = f"Overpass request failed: {last_error or 'unknown error'}"
            return result

        raw_elements = payload.get("elements", []) if isinstance(payload, dict) else []
        formatted = [
            _format_overpass_element(element)
            for element in raw_elements[: max(1, min(int(limit), 200))]
            if isinstance(element, dict)
        ]
        result["elements"] = formatted
        result["count"] = len(formatted)
        result["success"] = True
        if isinstance(payload, dict) and payload.get("remark"):
            result["remark"] = payload.get("remark")
        return result
    except requests.exceptions.Timeout:
        result["error"] = "Overpass request timed out."
    except requests.exceptions.RequestException as exc:
        result["error"] = f"Overpass request failed: {exc}"
    except Exception as exc:
        result["error"] = f"Unexpected error: {exc}"
    return result


def search_osm_pois_in_place(
    place_query: str,
    tag_filters: str,
    limit: int = 20,
    language: str = "en",
    use_area: bool = True,
) -> Dict[str, Any]:
    """Search osm pois in place helper."""
    result: Dict[str, Any] = {
        "place_query": place_query,
        "tag_filters": tag_filters,
        "count": 0,
        "features": [],
        "success": False,
        "error": None,
    }

    try:
        place_candidates = forward_geocode(place_query, limit=1, language=language)
        if not place_candidates.get("success") or not place_candidates.get("results"):
            result["error"] = place_candidates.get("error") or "Place not found."
            return result

        best_match = place_candidates["results"][0]
        filters = _parse_tag_filters(tag_filters)

        selector: str
        area_id = None
        if use_area:
            area_id = _osm_to_overpass_area_id(
                best_match.get("osm_type"), best_match.get("osm_id")
            )

        if area_id:
            selector = f"(area:{area_id})"
            query = f"""
[out:json][timeout:25];
(
{_build_overpass_union(filters, selector)}
);
out center;
"""
        else:
            bounding_box = _parse_nominatim_bounding_box(best_match.get("boundingbox"))
            selector = f"({bounding_box[0]},{bounding_box[1]},{bounding_box[2]},{bounding_box[3]})"
            query = f"""
[out:json][timeout:25];
(
{_build_overpass_union(filters, selector)}
);
out center;
"""

        overpass_result = overpass_query(query, timeout=25, limit=limit)
        result["features"] = overpass_result.get("elements", [])
        result["count"] = len(result["features"])
        result["area"] = {
            "display_name": best_match.get("display_name"),
            "bounding_box": (
                _parse_nominatim_bounding_box(best_match.get("boundingbox"))
                if best_match.get("boundingbox") is not None
                else None
            ),
            "overpass_area_id": area_id,
        }
        result["success"] = overpass_result.get("success", False)
        result["error"] = overpass_result.get("error")
        return result
    except Exception as exc:
        result["error"] = f"Unexpected error: {exc}"
        return result


def search_osm_nearby_features(
    latitude: float,
    longitude: float,
    radius_m: int,
    tag_filters: str,
    limit: int = 20,
    include_distance: bool = True,
) -> Dict[str, Any]:
    """Search osm nearby features helper."""
    result: Dict[str, Any] = {
        "center": {"latitude": latitude, "longitude": longitude},
        "radius_m": radius_m,
        "tag_filters": tag_filters,
        "count": 0,
        "features": [],
        "success": False,
        "error": None,
    }

    try:
        filters = _parse_tag_filters(tag_filters)
        selector = f"(around:{int(radius_m)},{float(latitude)},{float(longitude)})"
        query = f"""
[out:json][timeout:25];
(
{_build_overpass_union(filters, selector)}
);
out center;
"""
        overpass_result = overpass_query(query, timeout=25, limit=limit)
        features = overpass_result.get("elements", [])
        if include_distance and isinstance(features, list):
            for f in features:
                if not isinstance(f, dict):
                    continue
                f["distance_m"] = _haversine_distance_m(
                    latitude, longitude, f.get("latitude"), f.get("longitude")
                )
        result["features"] = features
        result["count"] = len(result["features"])
        result["success"] = overpass_result.get("success", False)
        result["error"] = overpass_result.get("error")
        return result
    except Exception as exc:
        result["error"] = f"Unexpected error: {exc}"
        return result


def search_osm_feature_pairs(
    place_query: str,
    anchor_tag_filters: str,
    nearby_tag_filters: str,
    radius_m: int = 200,
    limit: int = 20,
    language: str = "en",
) -> Dict[str, Any]:
    """Search osm feature pairs helper."""
    result: Dict[str, Any] = {
        "place_query": place_query,
        "anchor_tag_filters": anchor_tag_filters,
        "nearby_tag_filters": nearby_tag_filters,
        "radius_m": radius_m,
        "pair_count": 0,
        "pairs": [],
        "success": False,
        "error": None,
    }

    try:
        anchors = search_osm_pois_in_place(
            place_query=place_query,
            tag_filters=anchor_tag_filters,
            limit=max(limit * 5, 50),
            language=language,
        )
        nearby = search_osm_pois_in_place(
            place_query=place_query,
            tag_filters=nearby_tag_filters,
            limit=max(limit * 5, 50),
            language=language,
        )

        if not anchors.get("success"):
            result["error"] = anchors.get("error") or "Failed to find anchor features."
            return result
        if not nearby.get("success"):
            result["error"] = nearby.get("error") or "Failed to find nearby features."
            return result

        pairs: List[Dict[str, Any]] = []
        for anchor in anchors.get("features", []):
            anchor_lat = anchor.get("latitude")
            anchor_lon = anchor.get("longitude")
            for feature in nearby.get("features", []):
                distance_m = _haversine_distance_m(
                    anchor_lat,
                    anchor_lon,
                    feature.get("latitude"),
                    feature.get("longitude"),
                )
                if distance_m is None or distance_m > radius_m:
                    continue
                pairs.append(
                    {
                        "distance_m": round(distance_m, 2),
                        "anchor_feature": anchor,
                        "nearby_feature": feature,
                    }
                )

        pairs.sort(key=lambda item: item["distance_m"])
        result["pairs"] = pairs[: max(1, min(int(limit), 100))]
        result["pair_count"] = len(result["pairs"])
        result["success"] = True
        result["area"] = anchors.get("area")
        return result
    except Exception as exc:
        result["error"] = f"Unexpected error: {exc}"
        return result


def extract_location_from_text_func(text: str) -> list:
    """Extract location from text func helper."""
    pattern = r"\b([A-Z][a-z]+(?:\s[A-Z][a-z]+)*)\b"
    candidates = re.findall(pattern, text)

    known_places = {"Paris", "London", "New York", "Tokyo", "Beijing", "Sydney"}
    locations = [p for p in candidates if p in known_places]

    return locations or ["No place names recognized"]
