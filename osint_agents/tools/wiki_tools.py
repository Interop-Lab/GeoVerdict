"""Wikipedia REST and Action API query helpers."""

from __future__ import annotations

import os
import time
import threading
from typing import Dict, Literal, Optional, Tuple
from urllib.parse import quote

import requests

DEFAULT_USER_AGENT = os.environ.get(
    "WIKIPEDIA_USER_AGENT",
    "OSINT-Geolocation-Agent/1.0 (osint-geolocation; contact@example.com)",
)

_WIKI_MIN_INTERVAL_SEC = float(os.environ.get("OSINT_WIKI_MIN_INTERVAL_SEC", "1.0"))
_WIKI_CACHE_TTL_SEC = float(os.environ.get("OSINT_WIKI_CACHE_TTL_SEC", "3600"))
_wiki_lock = threading.Lock()
_wiki_last_request_at = 0.0
_wiki_cache: Dict[Tuple[str, str, str], Tuple[float, Dict]] = {}


def _wiki_throttle() -> None:
    global _wiki_last_request_at
    with _wiki_lock:
        now = time.monotonic()
        elapsed = now - _wiki_last_request_at
        if elapsed < _WIKI_MIN_INTERVAL_SEC:
            time.sleep(_WIKI_MIN_INTERVAL_SEC - elapsed)
        _wiki_last_request_at = time.monotonic()


def _wiki_cache_get(key: Tuple[str, str, str]) -> Optional[Dict]:
    entry = _wiki_cache.get(key)
    if not entry:
        return None
    expires_at, payload = entry
    if time.monotonic() > expires_at:
        _wiki_cache.pop(key, None)
        return None
    return dict(payload)


def _wiki_cache_set(key: Tuple[str, str, str], payload: Dict) -> None:
    _wiki_cache[key] = (time.monotonic() + _WIKI_CACHE_TTL_SEC, dict(payload))


def _wiki_request_with_retry(
    method: str,
    url: str,
    *,
    headers: Dict[str, str],
    timeout: int = 10,
    params: Optional[dict] = None,
    max_attempts: int = 4,
) -> requests.Response:
    last_resp: Optional[requests.Response] = None
    for attempt in range(max_attempts):
        _wiki_throttle()
        resp = requests.request(
            method,
            url,
            headers=headers,
            timeout=timeout,
            params=params,
        )
        last_resp = resp
        if resp.status_code not in (429, 502, 503, 504):
            return resp
        retry_after = int(resp.headers.get("Retry-After", 0) or 0)
        wait = retry_after if retry_after > 0 else min(30, 2 ** attempt)
        time.sleep(wait)
    assert last_resp is not None
    return last_resp


def query_wikipedia_rest_api(title: str, language: str = "en") -> Dict[str, any]:
    """Query wikipedia rest api helper."""
    result = {
        "title": title,
        "extract": None,
        "content_urls": {},
        "thumbnail": None,
        "coordinates": None,
        "success": False,
        "error": None,
    }

    cache_key = (title.strip().casefold(), language, "rest")
    cached = _wiki_cache_get(cache_key)
    if cached is not None:
        return cached

    try:
        base_url = f"https://{language}.wikipedia.org/api/rest_v1/page/summary"
        encoded_title = quote(title.replace(" ", "_"))
        api_url = f"{base_url}/{encoded_title}"

        response = _wiki_request_with_retry(
            "GET",
            api_url,
            headers={
                "User-Agent": DEFAULT_USER_AGENT,
                "Accept": "application/json",
            },
        )

        if response.status_code == 200:
            data = response.json()
            result["title"] = data.get("title", title)
            result["extract"] = data.get("extract", "")
            result["content_urls"] = data.get("content_urls", {})
            if "thumbnail" in data:
                result["thumbnail"] = {
                    "source": data["thumbnail"].get("source", ""),
                    "width": data["thumbnail"].get("width"),
                    "height": data["thumbnail"].get("height"),
                }
            if "coordinates" in data:
                result["coordinates"] = {
                    "lat": data["coordinates"].get("lat"),
                    "lon": data["coordinates"].get("lon"),
                }
            result["success"] = True
        elif response.status_code == 404:
            result["error"] = (
                f"Page not found: '{title}'. The page may not exist in {language} Wikipedia."
            )
        else:
            result["error"] = (
                f"API request failed with status code {response.status_code}: {response.text[:200]}"
            )

    except requests.exceptions.Timeout:
        result["error"] = "Request timeout. Please try again later."
    except requests.exceptions.RequestException as e:
        result["error"] = f"Network error: {str(e)}"
    except Exception as e:
        result["error"] = f"Unexpected error: {str(e)}"

    if result["success"]:
        _wiki_cache_set(cache_key, result)
    return result


def query_wikipedia_action_api(
    title: str, language: str = "en", extract_length: int = 500
) -> Dict[str, any]:
    """Query wikipedia action api helper."""
    result = {
        "title": title,
        "extract": None,
        "content_urls": {},
        "thumbnail": None,
        "coordinates": None,
        "success": False,
        "error": None,
    }

    cache_key = (title.strip().casefold(), language, "action")
    cached = _wiki_cache_get(cache_key)
    if cached is not None:
        return cached

    try:
        api_url = f"https://{language}.wikipedia.org/w/api.php"
        params = {
            "action": "query",
            "format": "json",
            "titles": title,
            "prop": "extracts|info|coordinates|pageimages",
            "exintro": "1",
            "explaintext": "1",
            "exchars": str(extract_length),
            "inprop": "url",
            "piprop": "thumbnail",
            "pithumbsize": "300",
            "colimit": "1",
        }

        response = _wiki_request_with_retry(
            "GET",
            api_url,
            headers={
                "User-Agent": DEFAULT_USER_AGENT,
                "Accept": "application/json",
            },
            params=params,
        )

        if response.status_code == 200:
            data = response.json()
            if "error" in data:
                result["error"] = (
                    f"API error: {data['error'].get('info', 'Unknown error')}"
                )
                return result

            if "query" in data and "pages" in data["query"]:
                pages = data["query"]["pages"]
                page_id = list(pages.keys())[0]
                page_data = pages[page_id]

                if "missing" in page_data:
                    result["error"] = (
                        f"Page not found: '{title}'. The page may not exist in {language} Wikipedia."
                    )
                    return result

                result["title"] = page_data.get("title", title)
                result["extract"] = page_data.get("extract", "")
                if "fullurl" in page_data:
                    result["content_urls"] = {
                        "desktop": {"page": page_data["fullurl"]},
                        "mobile": {"page": page_data["fullurl"]},
                    }
                if "thumbnail" in page_data:
                    result["thumbnail"] = {
                        "source": page_data["thumbnail"].get("source", ""),
                        "width": page_data["thumbnail"].get("width"),
                        "height": page_data["thumbnail"].get("height"),
                    }
                if "coordinates" in page_data and len(page_data["coordinates"]) > 0:
                    coord = page_data["coordinates"][0]
                    result["coordinates"] = {
                        "lat": coord.get("lat"),
                        "lon": coord.get("lon"),
                    }
                result["success"] = True
            else:
                result["error"] = "Unexpected API response format"
        else:
            result["error"] = (
                f"API request failed with status code {response.status_code}: {response.text[:200]}"
            )

    except requests.exceptions.Timeout:
        result["error"] = "Request timeout. Please try again later."
    except requests.exceptions.RequestException as e:
        result["error"] = f"Network error: {str(e)}"
    except Exception as e:
        result["error"] = f"Unexpected error: {str(e)}"

    if result["success"]:
        _wiki_cache_set(cache_key, result)
    return result


def query_wikipedia(
    title: str, language: str = "en", api_type: Literal["rest", "action"] = "rest"
) -> Dict[str, any]:
    """Query wikipedia helper."""
    if api_type == "action":
        return query_wikipedia_action_api(title=title, language=language)
    return query_wikipedia_rest_api(title=title, language=language)
