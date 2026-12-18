"""Commercial map adapters for Amap, Baidu, and Google Maps place search and geocoding."""

import os
import json
import time
import hashlib
import pathlib
import threading
from typing import Any, Dict, List, Optional

import requests
from dotenv import load_dotenv

from osint_agents.utils.logger import get_logger

logger = get_logger(__name__)
load_dotenv()

import random

_amap_keys_list = []
_amap_keys_lock = threading.Lock()

def set_amap_keys(keys: List[str]):
    global _amap_keys_list
    with _amap_keys_lock:
        _amap_keys_list = [k.strip() for k in keys if k.strip()]

def get_amap_api_key() -> Optional[str]:
    with _amap_keys_lock:
        if _amap_keys_list:
            return random.choice(_amap_keys_list)
            
    # Fallback to env var
    keys_str = os.getenv("AMAP_API_KEYS") or os.getenv("AMAP_API_KEY")
    if keys_str:
        pool = [k.strip() for k in keys_str.replace(";", ",").split(",") if k.strip()]
        if pool:
            return random.choice(pool)
    return None

AMAP_GEOCODE_URL = "https://restapi.amap.com/v3/geocode/geo"
AMAP_TEXT_SEARCH_URL = "https://restapi.amap.com/v3/place/text"
AMAP_NEARBY_SEARCH_URL = "https://restapi.amap.com/v3/place/around"

BAIDU_GEOCODE_URL = "https://api.map.baidu.com/geocoding/v3/"
BAIDU_PLACE_SEARCH_URL = "https://api.map.baidu.com/place/v2/search"

GOOGLE_GEOCODE_URL = "https://maps.googleapis.com/maps/api/geocode/json"
GOOGLE_PLACE_TEXT_URL = "https://maps.googleapis.com/maps/api/place/textsearch/json"
GOOGLE_PLACE_NEARBY_URL = "https://maps.googleapis.com/maps/api/place/nearbysearch/json"

DEFAULT_HEADERS = {
    "User-Agent": "osint-geolocation-agent/1.0",
    "Accept": "application/json",
}


def _missing_key_result(provider: str, env_name: str) -> Dict[str, Any]:
    return {
        "provider": provider,
        "success": False,
        "error": f"{env_name} environment variable not set.",
    }


_amap_lock = threading.Lock()
_amap_last_request_time = 0.0
_amap_key_last_request_time: Dict[str, float] = {}
_cache_lock = threading.Lock()
_local_cache = None


def _get_cache_filepath() -> pathlib.Path:
    workspace_root = pathlib.Path(__file__).parents[2]
    return workspace_root / ".amap_cache.json"


def _get_cache_key(method: str, url: str, params: Optional[Dict[str, Any]], json_body: Optional[Dict[str, Any]]) -> str:
    norm_params = {}
    if params:
        for k, v in params.items():
            if k not in ("key", "ak"):
                norm_params[k] = v
    norm_body = json_body or {}
    key_dict = {
        "method": method,
        "url": url,
        "params": norm_params,
        "json_body": norm_body
    }
    key_str = json.dumps(key_dict, sort_keys=True)
    return hashlib.md5(key_str.encode("utf-8")).hexdigest()


def _load_cache() -> Dict[str, Any]:
    global _local_cache
    if _local_cache is not None:
        return _local_cache
        
    cache_path = _get_cache_filepath()
    if cache_path.exists():
        try:
            with open(cache_path, "r", encoding="utf-8") as f:
                _local_cache = json.load(f)
                return _local_cache
        except Exception as e:
            logger.warning(f"Failed to read cache file {cache_path}: {e}")
            
    _local_cache = {}
    return _local_cache


def _save_cache(cache_data: Dict[str, Any]):
    global _local_cache
    _local_cache = cache_data
    cache_path = _get_cache_filepath()
    try:
        temp_path = cache_path.with_suffix(".tmp")
        with open(temp_path, "w", encoding="utf-8") as f:
            json.dump(cache_data, f, ensure_ascii=False, indent=2)
        if temp_path.exists():
            if cache_path.exists():
                cache_path.unlink()
            temp_path.rename(cache_path)
    except Exception as e:
        logger.warning(f"Failed to write cache file {cache_path}: {e}")


def _amap_wait_rate_limit(key: Optional[str] = None):
    global _amap_last_request_time
    if not key:
        with _amap_lock:
            now = time.time()
            elapsed = now - _amap_last_request_time
            target_delay = 0.35
            if elapsed < target_delay:
                time.sleep(target_delay - elapsed)
            _amap_last_request_time = time.time()
        return

    with _amap_lock:
        now = time.time()
        last_time = _amap_key_last_request_time.get(key, 0.0)
        target_delay = 0.35
        if now - last_time < target_delay:
            scheduled_time = last_time + target_delay
        else:
            scheduled_time = now
        _amap_key_last_request_time[key] = scheduled_time

    sleep_duration = scheduled_time - now
    if sleep_duration > 0:
        time.sleep(sleep_duration)


def _request_json(
    method: str,
    url: str,
    *,
    params: Optional[Dict[str, Any]] = None,
    json_body: Optional[Dict[str, Any]] = None,
    headers: Optional[Dict[str, str]] = None,
    timeout: int = 20,
) -> Any:
    is_amap = "restapi.amap.com" in url
    key = None
    if is_amap and params and isinstance(params, dict):
        key = params.get("key")

    if is_amap:
        # 1. Cache hit check
        cache_key = _get_cache_key(method, url, params, json_body)
        with _cache_lock:
            cache = _load_cache()
            if cache_key in cache:
                logger.info(f"[AMap Cache Hit] Key: {cache_key}")
                return cache[cache_key]

        # 2. Rate limit delay
        _amap_wait_rate_limit(key)

    max_retries = 3
    for attempt in range(max_retries + 1):
        try:
            response = requests.request(
                method=method,
                url=url,
                params=params,
                json=json_body,
                headers={**DEFAULT_HEADERS, **(headers or {})},
                timeout=timeout,
            )
            response.raise_for_status()
            payload = response.json()

            if is_amap and isinstance(payload, dict):
                if str(payload.get("status")) == "0":
                    infocode = str(payload.get("infocode", ""))
                    info = str(payload.get("info", ""))
                    retriable_codes = {"10003", "10022", "20000", "20001", "20002", "20003"}
                    is_retriable = (
                        infocode in retriable_codes 
                        or "limit" in info.lower() 
                        or "busy" in info.lower()
                        or "over" in info.lower()
                    )
                    if is_retriable and attempt < max_retries:
                        backoff = 1.0 * (2 ** attempt)
                        logger.warning(f"[AMap Rate Limit/Busy] infocode={infocode}, info={info}. Retrying in {backoff}s... (Attempt {attempt+1}/{max_retries})")
                        time.sleep(backoff)
                        _amap_wait_rate_limit(key)
                        continue

            if is_amap:
                with _cache_lock:
                    cache = _load_cache()
                    cache[cache_key] = payload
                    _save_cache(cache)

            return payload

        except (requests.exceptions.RequestException, Exception) as e:
            if attempt < max_retries:
                backoff = 1.0 * (2 ** attempt)
                logger.warning(f"[AMap Request Error] {e}. Retrying in {backoff}s... (Attempt {attempt+1}/{max_retries})")
                time.sleep(backoff)
                if is_amap:
                    _amap_wait_rate_limit(key)
                continue
            else:
                raise


def _base_result(provider: str, **kwargs: Any) -> Dict[str, Any]:
    return {
        "provider": provider,
        "success": False,
        "error": None,
        **kwargs,
    }


def _normalize_place_result(
    *,
    provider: str,
    name: Optional[str],
    address: Optional[str],
    latitude: Optional[float],
    longitude: Optional[float],
    place_id: Optional[str] = None,
    types: Optional[List[str]] = None,
    city: Optional[str] = None,
    province: Optional[str] = None,
    district: Optional[str] = None,
    raw: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    return {
        "provider": provider,
        "name": name,
        "address": address,
        "latitude": latitude,
        "longitude": longitude,
        "place_id": place_id,
        "types": types or [],
        "city": city,
        "province": province,
        "district": district,
        "raw": raw or {},
    }


def _split_lonlat(location: Optional[str]) -> tuple[Optional[float], Optional[float]]:
    if not location or not isinstance(location, str) or "," not in location:
        return None, None
    lng_str, lat_str = location.split(",", 1)
    return float(lat_str), float(lng_str)


def amap_geocode(address: str, city: Optional[str] = None) -> Dict[str, Any]:
    result = _base_result("amap", query=address, count=0, results=[])
    api_key = get_amap_api_key()
    if not api_key:
        return {**result, **_missing_key_result("amap", "AMAP_API_KEY")}

    try:
        payload = _request_json(
            "GET",
            AMAP_GEOCODE_URL,
            params={
                "key": api_key,
                "address": address,
                "city": city or "",
            },
        )
        if str(payload.get("status")) != "1":
            result["error"] = payload.get("info") or "AMap geocode request failed."
            return result

        results = []
        for item in payload.get("geocodes", []):
            latitude, longitude = _split_lonlat(item.get("location"))
            results.append(
                _normalize_place_result(
                    provider="amap",
                    name=item.get("formatted_address"),
                    address=item.get("formatted_address"),
                    latitude=latitude,
                    longitude=longitude,
                    place_id=item.get("adcode"),
                    city=item.get("city") if isinstance(item.get("city"), str) else None,
                    province=item.get("province"),
                    district=item.get("district"),
                    raw=item,
                )
            )
        result["results"] = results
        result["count"] = len(results)
        result["success"] = True
        return result
    except requests.exceptions.Timeout:
        result["error"] = "AMap geocode request timed out."
    except requests.exceptions.RequestException as exc:
        result["error"] = f"AMap geocode request failed: {exc}"
    except Exception as exc:
        result["error"] = f"Unexpected error: {exc}"
    return result


def amap_place_text_search(
    query: str,
    city: Optional[str] = None,
    types: Optional[str] = None,
    city_limit: bool = False,
    page: int = 1,
    offset: int = 10,
) -> Dict[str, Any]:
    result = _base_result("amap", query=query, count=0, results=[])
    api_key = get_amap_api_key()
    if not api_key:
        return {**result, **_missing_key_result("amap", "AMAP_API_KEY")}

    try:
        payload = _request_json(
            "GET",
            AMAP_TEXT_SEARCH_URL,
            params={
                "key": api_key,
                "keywords": query,
                "city": city or "",
                "types": types or "",
                "citylimit": "true" if city_limit else "false",
                "page": max(1, int(page)),
                "offset": max(1, min(int(offset), 50)),
                "extensions": "all",
            },
        )
        if str(payload.get("status")) != "1":
            result["error"] = payload.get("info") or "AMap place search request failed."
            return result

        rows = []
        for item in payload.get("pois", []):
            latitude, longitude = _split_lonlat(item.get("location"))
            rows.append(
                _normalize_place_result(
                    provider="amap",
                    name=item.get("name"),
                    address=item.get("address"),
                    latitude=latitude,
                    longitude=longitude,
                    place_id=item.get("id"),
                    types=[t for t in str(item.get("type") or "").split(";") if t],
                    city=item.get("cityname"),
                    province=item.get("pname"),
                    district=item.get("adname"),
                    raw=item,
                )
            )
        result["results"] = rows
        result["count"] = len(rows)
        result["success"] = True
        return result
    except requests.exceptions.Timeout:
        result["error"] = "AMap place search request timed out."
    except requests.exceptions.RequestException as exc:
        result["error"] = f"AMap place search request failed: {exc}"
    except Exception as exc:
        result["error"] = f"Unexpected error: {exc}"
    return result


def amap_place_nearby_search(
    latitude: float,
    longitude: float,
    radius_m: int,
    keywords: Optional[str] = None,
    types: Optional[str] = None,
    page: int = 1,
    offset: int = 10,
) -> Dict[str, Any]:
    result = _base_result(
        "amap",
        center={"latitude": latitude, "longitude": longitude},
        radius_m=radius_m,
        count=0,
        results=[],
    )
    api_key = get_amap_api_key()
    if not api_key:
        return {**result, **_missing_key_result("amap", "AMAP_API_KEY")}

    try:
        payload = _request_json(
            "GET",
            AMAP_NEARBY_SEARCH_URL,
            params={
                "key": api_key,
                "location": f"{longitude},{latitude}",
                "radius": max(1, min(int(radius_m), 50000)),
                "keywords": keywords or "",
                "types": types or "",
                "page": max(1, int(page)),
                "offset": max(1, min(int(offset), 50)),
                "extensions": "all",
            },
        )
        if str(payload.get("status")) != "1":
            result["error"] = payload.get("info") or "AMap nearby search request failed."
            return result

        rows = []
        for item in payload.get("pois", []):
            item_latitude, item_longitude = _split_lonlat(item.get("location"))
            rows.append(
                _normalize_place_result(
                    provider="amap",
                    name=item.get("name"),
                    address=item.get("address"),
                    latitude=item_latitude,
                    longitude=item_longitude,
                    place_id=item.get("id"),
                    types=[t for t in str(item.get("type") or "").split(";") if t],
                    city=item.get("cityname"),
                    province=item.get("pname"),
                    district=item.get("adname"),
                    raw=item,
                )
            )
        result["results"] = rows
        result["count"] = len(rows)
        result["success"] = True
        return result
    except requests.exceptions.Timeout:
        result["error"] = "AMap nearby search request timed out."
    except requests.exceptions.RequestException as exc:
        result["error"] = f"AMap nearby search request failed: {exc}"
    except Exception as exc:
        result["error"] = f"Unexpected error: {exc}"
    return result


def baidu_geocode(address: str, city: Optional[str] = None) -> Dict[str, Any]:
    result = _base_result("baidu", query=address, count=0, results=[])
    api_key = os.getenv("BAIDU_MAPS_API_KEY")
    if not api_key:
        return {**result, **_missing_key_result("baidu", "BAIDU_MAPS_API_KEY")}

    try:
        payload = _request_json(
            "GET",
            BAIDU_GEOCODE_URL,
            params={
                "address": address,
                "city": city or "",
                "output": "json",
                "ak": api_key,
            },
        )
        if int(payload.get("status", -1)) != 0:
            result["error"] = payload.get("msg") or "Baidu geocode request failed."
            return result

        geo = payload.get("result", {}) or {}
        location = geo.get("location", {}) or {}
        formatted_address = geo.get("formatted_address") or address
        rows = [
            _normalize_place_result(
                provider="baidu",
                name=formatted_address,
                address=formatted_address,
                latitude=location.get("lat"),
                longitude=location.get("lng"),
                place_id=geo.get("precise"),
                raw=geo,
            )
        ]
        result["results"] = rows
        result["count"] = len(rows)
        result["success"] = True
        return result
    except requests.exceptions.Timeout:
        result["error"] = "Baidu geocode request timed out."
    except requests.exceptions.RequestException as exc:
        result["error"] = f"Baidu geocode request failed: {exc}"
    except Exception as exc:
        result["error"] = f"Unexpected error: {exc}"
    return result


def baidu_place_text_search(
    query: str,
    region: Optional[str] = None,
    page_num: int = 0,
    page_size: int = 10,
    scope: int = 2,
) -> Dict[str, Any]:
    result = _base_result("baidu", query=query, count=0, results=[])
    api_key = os.getenv("BAIDU_MAPS_API_KEY")
    if not api_key:
        return {**result, **_missing_key_result("baidu", "BAIDU_MAPS_API_KEY")}

    try:
        payload = _request_json(
            "GET",
            BAIDU_PLACE_SEARCH_URL,
            params={
                "query": query,
                "region": region or "全国",
                "output": "json",
                "ak": api_key,
                "page_num": max(0, int(page_num)),
                "page_size": max(1, min(int(page_size), 20)),
                "scope": max(1, min(int(scope), 2)),
            },
        )
        if int(payload.get("status", -1)) != 0:
            result["error"] = payload.get("message") or "Baidu place search request failed."
            return result

        rows = []
        for item in payload.get("results", []):
            location = item.get("location", {}) or {}
            detail = item.get("detail_info", {}) or {}
            rows.append(
                _normalize_place_result(
                    provider="baidu",
                    name=item.get("name"),
                    address=item.get("address"),
                    latitude=location.get("lat"),
                    longitude=location.get("lng"),
                    place_id=item.get("uid"),
                    types=[item.get("detail_info", {}).get("type")] if detail.get("type") else [],
                    city=item.get("city"),
                    province=item.get("province"),
                    district=item.get("area"),
                    raw=item,
                )
            )
        result["results"] = rows
        result["count"] = len(rows)
        result["success"] = True
        return result
    except requests.exceptions.Timeout:
        result["error"] = "Baidu place search request timed out."
    except requests.exceptions.RequestException as exc:
        result["error"] = f"Baidu place search request failed: {exc}"
    except Exception as exc:
        result["error"] = f"Unexpected error: {exc}"
    return result


def baidu_place_nearby_search(
    latitude: float,
    longitude: float,
    radius_m: int,
    query: str,
    page_num: int = 0,
    page_size: int = 10,
    scope: int = 2,
) -> Dict[str, Any]:
    result = _base_result(
        "baidu",
        query=query,
        center={"latitude": latitude, "longitude": longitude},
        radius_m=radius_m,
        count=0,
        results=[],
    )
    api_key = os.getenv("BAIDU_MAPS_API_KEY")
    if not api_key:
        return {**result, **_missing_key_result("baidu", "BAIDU_MAPS_API_KEY")}

    try:
        payload = _request_json(
            "GET",
            BAIDU_PLACE_SEARCH_URL,
            params={
                "query": query,
                "location": f"{latitude},{longitude}",
                "radius": max(1, min(int(radius_m), 50000)),
                "output": "json",
                "ak": api_key,
                "page_num": max(0, int(page_num)),
                "page_size": max(1, min(int(page_size), 20)),
                "scope": max(1, min(int(scope), 2)),
            },
        )
        if int(payload.get("status", -1)) != 0:
            result["error"] = payload.get("message") or "Baidu nearby search request failed."
            return result

        rows = []
        for item in payload.get("results", []):
            location = item.get("location", {}) or {}
            detail = item.get("detail_info", {}) or {}
            rows.append(
                _normalize_place_result(
                    provider="baidu",
                    name=item.get("name"),
                    address=item.get("address"),
                    latitude=location.get("lat"),
                    longitude=location.get("lng"),
                    place_id=item.get("uid"),
                    types=[detail.get("type")] if detail.get("type") else [],
                    city=item.get("city"),
                    province=item.get("province"),
                    district=item.get("area"),
                    raw=item,
                )
            )
        result["results"] = rows
        result["count"] = len(rows)
        result["success"] = True
        return result
    except requests.exceptions.Timeout:
        result["error"] = "Baidu nearby search request timed out."
    except requests.exceptions.RequestException as exc:
        result["error"] = f"Baidu nearby search request failed: {exc}"
    except Exception as exc:
        result["error"] = f"Unexpected error: {exc}"
    return result


def google_geocode(address: str, language: str = "en") -> Dict[str, Any]:
    result = _base_result("google", query=address, count=0, results=[])
    api_key = os.getenv("GOOGLE_MAPS_API_KEY")
    if not api_key:
        return {**result, **_missing_key_result("google", "GOOGLE_MAPS_API_KEY")}

    try:
        payload = _request_json(
            "GET",
            GOOGLE_GEOCODE_URL,
            params={
                "address": address,
                "language": language,
                "key": api_key,
            },
        )
        if payload.get("status") != "OK":
            result["error"] = payload.get("error_message") or payload.get("status")
            return result

        rows = []
        for item in payload.get("results", []):
            geometry = item.get("geometry", {}) or {}
            location = geometry.get("location", {}) or {}
            address_components = item.get("address_components", []) or []
            rows.append(
                _normalize_place_result(
                    provider="google",
                    name=item.get("formatted_address"),
                    address=item.get("formatted_address"),
                    latitude=location.get("lat"),
                    longitude=location.get("lng"),
                    place_id=item.get("place_id"),
                    types=item.get("types", []),
                    city=_find_google_address_component(address_components, "locality"),
                    province=_find_google_address_component(
                        address_components, "administrative_area_level_1"
                    ),
                    district=_find_google_address_component(
                        address_components, "administrative_area_level_2"
                    ),
                    raw=item,
                )
            )
        result["results"] = rows
        result["count"] = len(rows)
        result["success"] = True
        return result
    except requests.exceptions.Timeout:
        result["error"] = "Google geocode request timed out."
    except requests.exceptions.RequestException as exc:
        result["error"] = f"Google geocode request failed: {exc}"
    except Exception as exc:
        result["error"] = f"Unexpected error: {exc}"
    return result


def _find_google_address_component(
    address_components: List[Dict[str, Any]], component_type: str
) -> Optional[str]:
    for component in address_components:
        if component_type in (component.get("types") or []):
            return component.get("long_name")
    return None


def google_place_text_search(
    query: str,
    region: Optional[str] = None,
    language: str = "en",
) -> Dict[str, Any]:
    result = _base_result("google", query=query, count=0, results=[])
    api_key = os.getenv("GOOGLE_MAPS_API_KEY")
    if not api_key:
        return {**result, **_missing_key_result("google", "GOOGLE_MAPS_API_KEY")}

    try:
        payload = _request_json(
            "GET",
            GOOGLE_PLACE_TEXT_URL,
            params={
                "query": query if not region else f"{query} {region}",
                "language": language,
                "key": api_key,
            },
        )
        if payload.get("status") not in {"OK", "ZERO_RESULTS"}:
            result["error"] = payload.get("error_message") or payload.get("status")
            return result

        rows = []
        for item in payload.get("results", []):
            geometry = item.get("geometry", {}) or {}
            location = geometry.get("location", {}) or {}
            rows.append(
                _normalize_place_result(
                    provider="google",
                    name=item.get("name"),
                    address=item.get("formatted_address"),
                    latitude=location.get("lat"),
                    longitude=location.get("lng"),
                    place_id=item.get("place_id"),
                    types=item.get("types", []),
                    raw=item,
                )
            )
        result["results"] = rows
        result["count"] = len(rows)
        result["success"] = True
        return result
    except requests.exceptions.Timeout:
        result["error"] = "Google place search request timed out."
    except requests.exceptions.RequestException as exc:
        result["error"] = f"Google place search request failed: {exc}"
    except Exception as exc:
        result["error"] = f"Unexpected error: {exc}"
    return result


def google_place_nearby_search(
    latitude: float,
    longitude: float,
    radius_m: int,
    keyword: Optional[str] = None,
    language: str = "en",
) -> Dict[str, Any]:
    result = _base_result(
        "google",
        center={"latitude": latitude, "longitude": longitude},
        radius_m=radius_m,
        keyword=keyword,
        count=0,
        results=[],
    )
    api_key = os.getenv("GOOGLE_MAPS_API_KEY")
    if not api_key:
        return {**result, **_missing_key_result("google", "GOOGLE_MAPS_API_KEY")}

    try:
        payload = _request_json(
            "GET",
            GOOGLE_PLACE_NEARBY_URL,
            params={
                "location": f"{latitude},{longitude}",
                "radius": max(1, min(int(radius_m), 50000)),
                "keyword": keyword or "",
                "language": language,
                "key": api_key,
            },
        )
        if payload.get("status") not in {"OK", "ZERO_RESULTS"}:
            result["error"] = payload.get("error_message") or payload.get("status")
            return result

        rows = []
        for item in payload.get("results", []):
            geometry = item.get("geometry", {}) or {}
            location = geometry.get("location", {}) or {}
            vicinity = item.get("vicinity")
            rows.append(
                _normalize_place_result(
                    provider="google",
                    name=item.get("name"),
                    address=vicinity,
                    latitude=location.get("lat"),
                    longitude=location.get("lng"),
                    place_id=item.get("place_id"),
                    types=item.get("types", []),
                    raw=item,
                )
            )
        result["results"] = rows
        result["count"] = len(rows)
        result["success"] = True
        return result
    except requests.exceptions.Timeout:
        result["error"] = "Google nearby search request timed out."
    except requests.exceptions.RequestException as exc:
        result["error"] = f"Google nearby search request failed: {exc}"
    except Exception as exc:
        result["error"] = f"Unexpected error: {exc}"
    return result
