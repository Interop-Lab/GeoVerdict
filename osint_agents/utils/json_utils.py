"""JSON extraction and response-normalization helpers."""

import json
import re
from typing import Dict, Any, Optional, List, Tuple
from osint_agents.utils.logger import get_logger

logger = get_logger(__name__)


def make_json_safe(value: Any) -> Any:
    """Recursively coerce non-JSON-native containers into serializable values.

    Converts ``set`` -> sorted ``list``, ``tuple`` -> ``list``, and dict keys ->
    ``str`` so the result can be passed to ``json.dump`` without
    ``TypeError: Object of type set is not JSON serializable``. Workflow
    ``results`` and evolution logs may carry ``set`` fields (e.g. processor
    tag sets like ``always_remove_output_for_tags``), so sanitize before
    persisting.
    """
    if isinstance(value, dict):
        return {str(k): make_json_safe(v) for k, v in value.items()}
    if isinstance(value, set):
        return [make_json_safe(v) for v in sorted(value, key=lambda x: str(x))]
    if isinstance(value, tuple):
        return [make_json_safe(v) for v in value]
    if isinstance(value, list):
        return [make_json_safe(v) for v in value]
    return value


def extract_json_from_text(text: str) -> Optional[str]:
    """Extract the first JSON-looking object or array from text."""
    if not isinstance(text, str):
        return None

    stripped = text.strip()
    if "```json" in text:
        json_start = text.find("```json") + 7
        json_end = text.find("```", json_start)
        if json_end > json_start:
            return text[json_start:json_end].strip()
    elif stripped.startswith("[") and "]" in stripped:
        json_end = stripped.rfind("]") + 1
        return stripped[:json_end]
    elif stripped.startswith("{") and "}" in stripped:
        json_end = stripped.rfind("}") + 1
        return stripped[:json_end]
    elif "[" in text and "]" in text:
        json_start = text.find("[")
        json_end = text.rfind("]") + 1
        return text[json_start:json_end]
    elif "{" in text and "}" in text:
        json_start = text.find("{")
        json_end = text.rfind("}") + 1
        return text[json_start:json_end]
    return None


def _preview_text(text: Any, limit: int = 300) -> str:
    raw = str(text or "").strip().replace("\r", " ").replace("\n", " ")
    compact = re.sub(r"\s+", " ", raw)
    if len(compact) <= limit:
        return compact
    return compact[:limit] + "..."


def _extract_fenced_json_blocks(text: str) -> List[str]:
    if not isinstance(text, str) or not text:
        return []
    blocks: List[str] = []
    for match in re.finditer(r"```(?:json)?\s*(.*?)```", text, flags=re.IGNORECASE | re.DOTALL):
        candidate = str(match.group(1) or "").strip()
        if candidate:
            blocks.append(candidate)
    return blocks


def _extract_json_candidates_raw_decode(text: str) -> List[str]:
    if not isinstance(text, str) or not text:
        return []
    decoder = json.JSONDecoder()
    candidates: List[str] = []
    seen: set[str] = set()
    for idx, ch in enumerate(text):
        if ch not in "{[":
            continue
        try:
            _, end = decoder.raw_decode(text, idx)
        except json.JSONDecodeError:
            continue
        candidate = text[idx:end].strip()
        if candidate and candidate not in seen:
            seen.add(candidate)
            candidates.append(candidate)
    return candidates


def _json_candidates_from_text(text: str) -> List[Tuple[str, str]]:
    candidates: List[Tuple[str, str]] = []
    seen: set[str] = set()

    for block in _extract_fenced_json_blocks(text):
        if block not in seen:
            seen.add(block)
            candidates.append(("fenced_json", block))

    for candidate in _extract_json_candidates_raw_decode(text):
        if candidate not in seen:
            seen.add(candidate)
            candidates.append(("raw_decode", candidate))

    legacy = extract_json_from_text(text)
    if legacy and legacy not in seen:
        seen.add(legacy)
        candidates.append(("legacy_span", legacy))

    return candidates


def _content_to_text(content: Any) -> str:
    if isinstance(content, list):
        parts: List[str] = []
        for item in content:
            if isinstance(item, str):
                text = item.strip()
            elif isinstance(item, dict):
                text = str(item.get("text") or "").strip()
            else:
                text = str(item).strip()
            if text:
                parts.append(text)
        return "\n".join(parts).strip()
    if content is None:
        return ""
    return str(content).strip()


def parse_agent_response(result: Any) -> str:
    """Extract the text payload from a LangChain-style agent response."""
    msgs = result.get("messages") if isinstance(result, dict) else None
    if isinstance(msgs, list) and msgs:
        # Tool-calling agents often end with a ToolMessage or an AIMessage with empty content.
        # Scan backwards; prefer JSON with region_bundles over trailing tool errors.
        collected: list[str] = []
        for m in reversed(msgs):
            content_str = _content_to_text(getattr(m, "content", None))

            if content_str:
                collected.append(content_str)

        if collected:
            for c in collected:
                if '"region_bundles"' in c or (
                    c.strip().startswith("{") and "region_bundles" in c
                ):
                    return c
            for c in collected:
                if not c.strip().startswith("Error:"):
                    return c
            return collected[0]

        # Fallback: stringify the last message if everything was empty.
        last_message = msgs[-1]
        return _content_to_text(getattr(last_message, "content", last_message))

    if isinstance(result, str):
        return result.strip()

    if hasattr(result, "content"):
        content_str = _content_to_text(getattr(result, "content", None))
        if content_str:
            return content_str

    return str(result)


def parse_tool_call(tool_call: Any, iteration: int) -> Optional[Dict[str, Any]]:
    """Parse a tool call into name, ID, and argument fields."""
    if isinstance(tool_call, dict):
        tool_name = tool_call.get("name") or tool_call.get("function", {}).get("name")
        tool_call_id = tool_call.get("id", f"call_{iteration}")
        func_dict = tool_call.get("function", {})
        arguments_str = (
            func_dict.get("arguments", "{}") if isinstance(func_dict, dict) else "{}"
        )
    else:
        tool_name = getattr(tool_call, "name", None) or getattr(
            getattr(tool_call, "function", None), "name", None
        )
        tool_call_id = getattr(tool_call, "id", f"call_{iteration}")
        func_obj = getattr(tool_call, "function", None)
        arguments_str = getattr(func_obj, "arguments", "{}") if func_obj else "{}"

    if not tool_name:
        return None

    try:
        arguments = (
            json.loads(arguments_str)
            if isinstance(arguments_str, str)
            else arguments_str
        )
    except json.JSONDecodeError:
        logger.warning(f"Failed to parse tool arguments: {arguments_str}")
        arguments = {}

    return {"name": tool_name, "id": tool_call_id, "arguments": arguments}


def safe_json_loads(
    json_str: str,
    *,
    attempt_repair: bool = True,
    log_failures: bool = True,
    label: str = "",
    preview: str = "",
) -> Optional[Any]:
    """
    Best-effort JSON parsing with small, deterministic repairs.

    Repairs (when enabled):
    - Remove trailing commas before '}' / ']'
    - Trim to the last closing brace/bracket when extra text is appended
    - Fix truncated JSON by closing open strings, arrays, and objects
    """
    if not json_str or not isinstance(json_str, str):
        return None

    try:
        return json.loads(json_str)
    except json.JSONDecodeError:
        if not attempt_repair:
            return None

    s = json_str.strip()
    s = re.sub(r",\s*}", "}", s)
    s = re.sub(r",\s*]", "]", s)

    # If extra text got appended, trim to the last plausible closer
    last_obj = s.rfind("}")
    last_arr = s.rfind("]")
    last_end = max(last_obj, last_arr)
    if last_end > 0:
        s = s[: last_end + 1]

    try:
        return json.loads(s)
    except json.JSONDecodeError:
        pass  # Continue with more aggressive repairs

    # Aggressive repair for truncated JSON
    # Close any unclosed strings, arrays, and objects
    s = _repair_truncated_json(s)

    try:
        return json.loads(s)
    except json.JSONDecodeError as e:
        if log_failures:
            label_text = f" [{label}]" if label else ""
            preview_text = preview or _preview_text(json_str)
            logger.warning(
                f"safe_json_loads failed after repair{label_text}: {e}; preview={preview_text}"
            )
        return None


def _repair_truncated_json(s: str) -> str:
    """
    Attempt to repair truncated JSON by closing open structures.
    
    Handles:
    - Unclosed strings (add closing quote)
    - Unclosed arrays (add closing bracket)
    - Unclosed objects (add closing brace)
    """
    # Track open/close counts
    brace_count = 0
    bracket_count = 0
    in_string = False
    escape_next = False
    
    for i, char in enumerate(s):
        if escape_next:
            escape_next = False
            continue
        if char == '\\':
            escape_next = True
            continue
        if char == '"' and not escape_next:
            in_string = not in_string
        elif not in_string:
            if char == '{':
                brace_count += 1
            elif char == '}':
                brace_count -= 1
            elif char == '[':
                bracket_count += 1
            elif char == ']':
                bracket_count -= 1
    
    result = s
    
    # If we're still in a string, close it
    if in_string:
        # Find the last unescaped quote position
        result = result + '"'
    
    # Close any unclosed arrays
    while bracket_count > 0:
        result = result + ']'
        bracket_count -= 1
    
    # Close any unclosed objects
    while brace_count > 0:
        result = result + '}'
        brace_count -= 1
    
    # Handle trailing commas in arrays/objects
    result = re.sub(r',\s*]$', ']', result)
    result = re.sub(r',\s*}$', '}', result)

    # Truncated mid-key (e.g. ..."anchor_clues) — drop dangling key fragment
    result = re.sub(r",\s*\"[^\"]*$", "", result)
    result = re.sub(r',?\s*"[^"]*"\s*$', "", result)
    result = re.sub(r',\s*$', "", result)

    return result


def extract_region_bundles_from_text(text: str) -> List[Dict[str, Any]]:
    """Best-effort extraction of region_bundles[] from full or truncated LLM output.

    Uses JSONDecoder.raw_decode to pull complete objects even when the array
    or final bundle is cut off mid-field.
    """
    if not text or not isinstance(text, str):
        return []

    # Fast path: normal parse
    parsed = safe_json_loads_from_text(text, attempt_repair=True)
    if isinstance(parsed, dict):
        bundles = parsed.get("region_bundles")
        if isinstance(bundles, list) and bundles:
            return [b for b in bundles if isinstance(b, dict) and b.get("id")]

    marker = '"region_bundles"'
    idx = text.find(marker)
    if idx < 0:
        return []
    arr_start = text.find("[", idx)
    if arr_start < 0:
        return []

    decoder = json.JSONDecoder()
    bundles: List[Dict[str, Any]] = []
    pos = arr_start + 1
    n = len(text)
    while pos < n:
        while pos < n and text[pos] in " \t\n\r,":
            pos += 1
        if pos >= n or text[pos] == "]":
            break
        if text[pos] != "{":
            nxt = text.find("{", pos)
            if nxt < 0:
                break
            pos = nxt
        try:
            obj, end = decoder.raw_decode(text, pos)
            if isinstance(obj, dict) and obj.get("id"):
                bundles.append(obj)
            pos = end
        except json.JSONDecodeError:
            chunk = text[pos:]
            incomplete_key = re.search(r",\s*\"[^\"]*$", chunk)
            if incomplete_key:
                chunk = chunk[: incomplete_key.start()]
            repaired = _repair_truncated_json(chunk)
            try:
                obj, _ = decoder.raw_decode(repaired, 0)
                if isinstance(obj, dict) and obj.get("id"):
                    bundles.append(obj)
            except json.JSONDecodeError:
                pass
            nxt = text.find("{", pos + 1)
            if nxt < 0:
                break
            pos = nxt

    return bundles


def safe_json_loads_from_text(
    text: str,
    *,
    attempt_repair: bool = True,
    log_failures: bool = True,
    label: str = "",
) -> Optional[Any]:
    """
    Extract JSON substring from free-form text, then parse with safe_json_loads.
    """
    text = text or ""
    preview = _preview_text(text)
    candidates = _json_candidates_from_text(text)
    if not candidates:
        if log_failures:
            label_text = f" [{label}]" if label else ""
            logger.warning(f"safe_json_loads_from_text found no JSON candidate{label_text}; preview={preview}")
        return None
    for source, candidate in candidates[:-1]:
        parsed = safe_json_loads(
            candidate,
            attempt_repair=attempt_repair,
            log_failures=False,
            label=f"{label}/{source}" if label else source,
            preview=preview,
        )
        if parsed is not None:
            return parsed
    source, candidate = candidates[-1]
    return safe_json_loads(
        candidate,
        attempt_repair=attempt_repair,
        log_failures=log_failures,
        label=f"{label}/{source}" if label else source,
        preview=preview,
    )


def _float_coord(v: Any) -> Optional[float]:
    """Parse a single latitude/longitude value to float or None."""
    if v is None:
        return None
    if isinstance(v, bool):
        return None
    if isinstance(v, (int, float)):
        x = float(v)
        if x != x:  # NaN
            return None
        return x
    if isinstance(v, str):
        s = v.strip()
        if not s:
            return None
        try:
            return float(s)
        except ValueError:
            return None
    return None


def gps_from_geo_candidate(candidate: Dict[str, Any]) -> Dict[str, Optional[float]]:
    """
    Normalize WGS84 GPS from a Locator JSON candidate (or compatible dict).

    Recognizes, in order of precedence for each axis:
    - ``candidate["gps"]`` with ``lat`` / ``lon`` or ``latitude`` / ``longitude`` / ``lng``
    - top-level ``lat`` / ``lon`` (or latitude/longitude/lng; ``lot`` treated as lon typo)
    - ``candidate["location"]`` with the same key variants
    """
    if not isinstance(candidate, dict):
        return {"lat": None, "lon": None}

    lat: Optional[float] = None
    lon: Optional[float] = None

    def pick_lat_lon(d: Dict[str, Any]) -> tuple[Optional[float], Optional[float]]:
        la = _float_coord(d.get("lat"))
        if la is None:
            la = _float_coord(d.get("latitude"))
        lo = _float_coord(d.get("lon"))
        if lo is None:
            lo = _float_coord(d.get("longitude"))
        if lo is None:
            lo = _float_coord(d.get("lng"))
        if lo is None:
            lo = _float_coord(d.get("lot"))
        return la, lo

    g = candidate.get("gps")
    if isinstance(g, dict):
        lat, lon = pick_lat_lon(g)

    if lat is None or lon is None:
        t_lat, t_lon = pick_lat_lon(candidate)
        if lat is None:
            lat = t_lat
        if lon is None:
            lon = t_lon

    loc = candidate.get("location")
    if isinstance(loc, dict):
        l_lat, l_lon = pick_lat_lon(loc)
        if lat is None:
            lat = l_lat
        if lon is None:
            lon = l_lon

    return {"lat": lat, "lon": lon}
