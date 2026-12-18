from __future__ import annotations

import json
import re
from functools import lru_cache
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

_DATA_DIR = Path(__file__).resolve().parent.parent / "data"

@lru_cache(maxsize=1)
def get_constraint() -> bool:
    try:
        import osint_agents.constraint  # noqa: F401
        return True
    except ImportError:
        return False

def normalize_location_tokens(values: List[Any]) -> List[str]:
    tokens: List[str] = []
    seen = set()
    for value in values or []:
        if value is None:
            continue
        text = str(value).strip()
        if not text:
            continue
        parts = re.split(r"[,\uff0c;/|>\n]+", text)
        for part in parts:
            cleaned = str(part).strip()
            key = cleaned.lower()
            if cleaned and key not in seen:
                seen.add(key)
                tokens.append(cleaned)
    return tokens


def is_constraint_country_token(value: Any) -> bool:
    # Delegate to the optional constraint module; global mode has no such concept.
    if not get_constraint():
        return False
    from osint_agents import constraint
    return constraint.is_constraint_country_token(value)


def is_macro_region_token(value: Any) -> bool:
    # Delegate to the optional constraint module; global mode has no macro region.
    if not get_constraint():
        return False
    from osint_agents import constraint
    return constraint.is_macro_region_token(value)


def is_direct_admin_region(value: Any) -> bool:
    """Delegate to the optional constraint module."""
    if not get_constraint():
        return False
    from osint_agents import constraint
    return constraint.is_direct_admin_region(value)


def looks_like_county_token(value: Any) -> bool:
    """Delegate to the optional constraint module."""
    if not get_constraint():
        return False
    from osint_agents import constraint
    return constraint.looks_like_county_token(value)


def resolve_admin_hierarchy(tokens: List[str]) -> Dict[str, Optional[str]]:
    """Resolve an administrative hierarchy through the constraint module."""
    from osint_agents import constraint
    return constraint.resolve_admin_hierarchy(tokens)


def _division_index() -> Dict[str, Any]:
    """Return the constraint module's division index."""
    from osint_agents import constraint
    return constraint._division_index()


def load_townships() -> Dict[str, List[Dict[str, Any]]]:
    """Load township records from the constraint module."""
    from osint_agents import constraint
    return constraint.load_townships()


def load_townships_pinyin() -> Dict[str, Any]:
    """Load township pinyin records from the constraint module."""
    from osint_agents import constraint
    return constraint.load_townships_pinyin()





def location_from_geo_path(geo_path: List[str]) -> Dict[str, Optional[str]]:
    location: Dict[str, Optional[str]] = {
        "country": None,
        "region": None,
        "state": None,
        "city": None,
        "county": None,
        "township": None,
        "street": None,
    }
    path = [str(value).strip() for value in (geo_path or []) if str(value or "").strip()]
    if not path:
        return location

    # Macro regions do not enter admin_chain; preserve other tokens as path terms.
    if get_constraint() and is_macro_region_token(path[0]):
        location["region"] = path[0]
        path = path[1:]
    if not path:
        return location

    country = path[0]
    rest = path[1:]

    if get_constraint() and is_constraint_country_token(country):
        from osint_agents import constraint
        if rest and is_macro_region_token(rest[0]):
            location["region"] = rest[0]
            rest = rest[1:]
        resolved = resolve_admin_hierarchy(rest)
        resolved["country"] = constraint.DEFAULT_COUNTRY
        resolved["region"] = location.get("region")
        return resolved

    if get_constraint():
        from osint_agents import constraint
        resolved = resolve_admin_hierarchy(path)
        if resolved.get("state"):
            resolved["country"] = constraint.DEFAULT_COUNTRY
            resolved["region"] = resolved.get("region") or location.get("region")
            return resolved

    # Otherwise map the path positionally, with path[0] as country.
    location["country"] = country
    slot_order = ["state", "city", "county", "township", "street"]
    for key, value in zip(slot_order, rest):
        location[key] = value
    return location


def admin_chain_from_geo_path(geo_path: List[str]) -> List[Dict[str, str]]:
    loc = location_from_geo_path(geo_path)
    chain: List[Dict[str, str]] = []
    # L0=World is prompt-only and never written into admin_chain.
    if loc.get("country"):
        chain.append({"level": "L1", "name": str(loc["country"])})
    if loc.get("state"):
        chain.append({"level": "L2", "name": str(loc["state"])})
    if loc.get("city") and (loc.get("city") != loc.get("state") or not loc.get("county")):
        chain.append({"level": "L3", "name": str(loc["city"])})
    if loc.get("county"):
        chain.append({"level": "L4", "name": str(loc["county"])})
    if loc.get("township"):
        chain.append({"level": "L5", "name": str(loc.get("township"))})
    if loc.get("street"):
        chain.append({"level": "L6", "name": str(loc["street"])})
    return chain


def semantic_depth_from_geo_path(geo_path: List[str]) -> int:
    loc = location_from_geo_path(geo_path)
    if loc.get("street"):
        return 6
    if loc.get("township"):
        return 5
    if loc.get("county"):
        return 4
    if loc.get("city"):
        return 3
    if loc.get("state"):
        return 2
    if loc.get("country") or loc.get("region"):
        return 1
    return 0
