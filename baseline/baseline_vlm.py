"""
VLM one-shot geolocation baseline.

This script sends one full image and a fixed prompt to an OpenAI-compatible VLM
endpoint, parses one JSON geolocation prediction, and computes Haversine error
against the benchmark ground truth. It is the direct-prompting comparator for
GeoVerdict.

Output layout:
    results/<model_slug>/
        results.csv          Per-image prediction CSV with distance, tokens, and runtime.
        stats.json           Aggregate metric summary.
        run_config.json      Run configuration record.
        raw/<image_id>.json  Raw per-image response, parsed JSON, token usage, and runtime.

Usage:
    python baseline_vlm.py --model MODEL_NAME --data benchmark/GeoVerdict-Bench/GeoVerdict-Bench.csv \
        --img-dir benchmark/GeoVerdict-Bench/images --out-dir results

Environment:
    OPENAI_BASE_URL    OpenAI-compatible VLM API endpoint.
    OPENAI_API_KEY     API key.
"""

import os
import csv
import sys
import json
import math
import base64
import asyncio
import argparse
import io
import re
import time
import datetime
from pathlib import Path
from typing import Optional, Tuple, Dict, List, Any

try:
    from openai import AsyncOpenAI
except ImportError:
    print("[ERROR] Install openai first: pip install openai")
    sys.exit(1)

try:
    from PIL import Image
except ImportError:
    print("[ERROR] Install Pillow first: pip install Pillow")
    sys.exit(1)


MAX_IMAGE_BYTES = int(os.environ.get("OSINT_MAX_IMAGE_BYTES", str(3 * 1024 * 1024)))
MAX_IMAGE_LONGEST_SIDE = int(os.environ.get("OSINT_MAX_IMAGE_LONGEST_SIDE", "4096"))


def _to_rgb(img: Image.Image) -> Image.Image:
    if img.mode in ("RGBA", "LA") or (
        img.mode == "P" and "transparency" in getattr(img, "info", {})
    ):
        bg = Image.new("RGB", img.size, (255, 255, 255))
        bg.paste(img.convert("RGBA"), mask=img.convert("RGBA").split()[-1])
        return bg
    return img.convert("RGB")


def encode_image(image_path: str) -> str:
    """Encode an image as a base64 data URI, recompressing oversized files."""
    ext = Path(image_path).suffix.lower()
    mime_map = {
        ".jpg": "image/jpeg", ".jpeg": "image/jpeg", ".png": "image/png",
        ".webp": "image/webp", ".gif": "image/gif", ".bmp": "image/bmp",
    }
    mime_type = mime_map.get(ext, "image/jpeg")
    file_size = os.path.getsize(image_path)

    if file_size <= MAX_IMAGE_BYTES and mime_type == "image/jpeg":
        with open(image_path, "rb") as f:
            b64 = base64.b64encode(f.read()).decode("utf-8")
        return f"data:{mime_type};base64,{b64}"

    if file_size <= MAX_IMAGE_BYTES and mime_type in ("image/png", "image/webp"):
        with open(image_path, "rb") as f:
            b64 = base64.b64encode(f.read()).decode("utf-8")
        return f"data:{mime_type};base64,{b64}"

    with Image.open(image_path) as img:
        img = _to_rgb(img)
        longest = max(img.size)
        scale = 1.0
        if longest > MAX_IMAGE_LONGEST_SIDE:
            scale = MAX_IMAGE_LONGEST_SIDE / longest

        qualities = (95, 88, 80, 70, 60, 50, 40, 30)
        while scale >= 0.125:
            w = max(1, int(img.size[0] * scale))
            h = max(1, int(img.size[1] * scale))
            resized = img if scale >= 1.0 else img.resize((w, h), Image.LANCZOS)
            for q in qualities:
                buf = io.BytesIO()
                resized.save(buf, format="JPEG", quality=q, optimize=True)
                raw = buf.getvalue()
                if len(raw) <= MAX_IMAGE_BYTES:
                    b64 = base64.b64encode(raw).decode("utf-8")
                    return f"data:image/jpeg;base64,{b64}"
            scale *= 0.75

    raise ValueError(f"Unable to encode image within {MAX_IMAGE_BYTES} bytes: {image_path}")

BASELINE_SYSTEM_PROMPT = """\
<role>
You are a geolocation analysis expert. Your task is to analyze a single photo and infer its most probable location anywhere in the world.
</role>

<geographic_scope>
This task covers the entire world. Output the location that best matches the visual evidence, regardless of country.
- Do NOT default to any single country; infer from the evidence.
- If garbled text or blurry cues are ambiguous, note the uncertainty rather than forcing a conclusion.
</geographic_scope>

<core_methodology>
Evidence Framework (examine each dimension):
Q1 Natural & Climate: vegetation types, terrain, lighting conditions, climate indicators
Q2 Culture & Architecture: building materials, roof styles, architectural motifs, script types, religious symbols
Q3 Infrastructure & Transport: road markings, driving side, streetlight designs, license plate format, vehicle types
Q4 Urban Fabric: building density and height, infrastructure quality level, signage systems, pavement patterns, utility poles
Q5 Human & Contextual Cues: clothing styles, commercial signs, activity patterns

Regional Urban Typology Knowledge (apply for disambiguation):
- Megacities: high-density towers, mixed legacy + modern infrastructure
- Historic core cities: alley networks, courtyard houses, preserved old towns
- Coastal export zones: industrial parks, manufacturing facilities
- Inland capitals: mid-rise commercial cores, lower infrastructure density
- Border/ethnic minority regions: bilingual signage, distinctive architecture
- Colonial heritage regions: left-hand traffic, mixed architectural styles

Geographic Reasoning Rules:
- Explicit evidence >= 40%, implicit geographic knowledge <= 60%
- Prefer coarse-but-correct over precise-but-wrong
- If only country/region-level is certain, output that level and leave finer fields null
- Confidence bands: low (0.30-0.45), medium (0.46-0.65), high (0.66-0.85)
- NEVER fabricate specific landmarks or streets not visible in the image
</core_methodology>

<output_format>
Return ONLY a single valid JSON object. No markdown, no explanation outside the JSON.

{
  "reasoning": "Systematic chain-of-thought: list key visual clues found (Q1-Q5), map them to geographic regions, explain elimination of alternatives, and conclude with most probable location",
  "location": {
    "country": "country name (mandatory)",
    "province": "province/state/region name, null if uncertain",
    "prefecture": "prefecture/city name, null if uncertain",
    "county": "county/district name, null if uncertain",
    "township": "township/subdistrict name, null if uncertain",
    "specific site": "street name or POI address tail, null if uncertain"
  },
  "gps": {
    "lat": <latitude as float>,
    "lon": <longitude as float>
  },
  "confidence": <float 0.0-1.0>,
  "confidence_band": "<low|medium|high>"
}

GPS coordinate constraints:
- MUST be standard coordinates
- Point to the most probable specific location (city center if district is uncertain)
- Never use 0,0 or obviously wrong coordinates
</output_format>
"""

BASELINE_USER_PROMPT = """\
Analyze this photo and determine its most probable location anywhere in the world.

Steps:
1. Examine all visual evidence using the Q1-Q5 framework (vegetation, architecture, signage, infrastructure, human cues)
2. Apply regional geographic knowledge to narrow down country -> state/province -> city -> district
3. Eliminate alternative regions with reasoning
4. Output your best location estimate with GPS coordinates

Return ONLY valid JSON. No text outside the JSON object.
"""

_REASONING_FIELD_LINE = (
    '  "reasoning": "Systematic chain-of-thought: list key visual clues found (Q1-Q5), '
    'map them to geographic regions, explain elimination of alternatives, '
    'and conclude with most probable location",\n'
)
_RETURN_ONLY_LINE = (
    'Return ONLY a single valid JSON object. No markdown, no explanation outside the JSON.'
)

if (_REASONING_FIELD_LINE not in BASELINE_SYSTEM_PROMPT
        or _RETURN_ONLY_LINE not in BASELINE_SYSTEM_PROMPT):
    raise RuntimeError(
        "BASELINE_SYSTEM_PROMPT changed; update the gemini-3 no-reasoning variant."
    )

BASELINE_SYSTEM_PROMPT_NO_REASONING = (
    BASELINE_SYSTEM_PROMPT
    .replace(_REASONING_FIELD_LINE, '')
    .replace(
        _RETURN_ONLY_LINE,
        _RETURN_ONLY_LINE + ' Do NOT include a "reasoning" field - output only '
        'location, gps, confidence, confidence_band.',
    )
)


def _baseline_system_prompt(model: str) -> str:
    """Return the baseline system prompt variant for a model family."""
    if model.startswith("gemini-3"):
        return BASELINE_SYSTEM_PROMPT_NO_REASONING
    return BASELINE_SYSTEM_PROMPT

def _extract_json(text: str) -> Optional[Dict]:
    """Extract a JSON object from model output, including fenced Markdown blocks."""
    text = text.strip()
    if text.startswith("```"):
        lines = text.split("\n")
        inner = lines[1:] if len(lines) > 1 else lines
        if inner and inner[-1].strip() == "```":
            inner = inner[:-1]
        text = "\n".join(inner).strip()

    try:
        return json.loads(text)
    except json.JSONDecodeError:
        pass

    start = text.find("{")
    if start == -1:
        return None
    depth = 0
    for i, ch in enumerate(text[start:], start):
        if ch == "{":
            depth += 1
        elif ch == "}":
            depth -= 1
            if depth == 0:
                try:
                    return json.loads(text[start: i + 1])
                except json.JSONDecodeError:
                    return None
    return None


async def query_vlm(
    client: AsyncOpenAI,
    model: str,
    image_path: str,
    semaphore: asyncio.Semaphore,
    retries: int = 2,
) -> Tuple[Optional[Dict], str, Dict[str, Any]]:
    """Send one image to the VLM and return parsed JSON, raw text, and usage metadata."""
    empty_usage: Dict[str, Any] = {
        "tokens_in": 0, "tokens_out": 0, "tokens_total": 0,
        "finish_reason": None, "reasoning_tokens": None,
    }
    async with semaphore:
        for attempt in range(retries + 1):
            try:
                data_uri = encode_image(image_path)
                kwargs = {
                    "model": model,
                    "messages": [
                        {"role": "system", "content": _baseline_system_prompt(model)},
                        {
                            "role": "user",
                            "content": [
                                {
                                    "type": "image_url",
                                    "image_url": {"url": data_uri},
                                },
                                {"type": "text", "text": BASELINE_USER_PROMPT},
                            ],
                        },
                    ],
                    "temperature": 1.0,
                }
                if model == "gpt-5.4":
                    kwargs["extra_body"] = {"reasoning": {"effort": "none"}}
                if model.startswith("gemini-3"):
                    kwargs["extra_body"] = {"extra_body": {"google": {"thinking_config": {
                        "thinking_level": "low", "include_thoughts": True}}}}
                if model.startswith("doubao"):
                    kwargs["extra_body"] = {"thinking": {"type": "disabled"}}
                    kwargs["max_tokens"] = 16000
                if model.startswith("qwen"):
                    kwargs["extra_body"] = {"enable_thinking": False}

                response = await client.chat.completions.create(**kwargs)
                choice = response.choices[0]
                raw = choice.message.content or ""
                parsed = _extract_json(raw)
                if model.startswith("gemini-3") and parsed is not None:
                    msg_dump = choice.message.model_dump() if hasattr(choice.message, "model_dump") else {}
                    parsed["reasoning"] = msg_dump.get("reasoning_content") or ""
                    raw = json.dumps(parsed, ensure_ascii=False)
                usage: Dict[str, Any] = dict(empty_usage)
                if response.usage:
                    usage["tokens_in"] = response.usage.prompt_tokens or 0
                    usage["tokens_out"] = response.usage.completion_tokens or 0
                    usage["tokens_total"] = response.usage.total_tokens or 0
                    ctd = getattr(response.usage, "completion_tokens_details", None)
                    if ctd is not None:
                        usage["reasoning_tokens"] = getattr(ctd, "reasoning_tokens", None)
                usage["finish_reason"] = choice.finish_reason
                return parsed, raw, usage
            except Exception as e:
                if attempt < retries:
                    wait = 2 ** attempt
                    print(f"  [WARN] VLM call failed (attempt {attempt + 1}); retrying in {wait}s: {e}")
                    await asyncio.sleep(wait)
                else:
                    print(f"  [ERROR] VLM call failed after all retries: {e}")
                    return None, "", empty_usage
    return None, "", empty_usage

def haversine_km(lat1: float, lon1: float, lat2: float, lon2: float) -> float:
    """Return great-circle distance in kilometers using the Haversine formula."""
    R = 6371.0
    phi1, phi2 = math.radians(lat1), math.radians(lat2)
    dphi = math.radians(lat2 - lat1)
    dlam = math.radians(lon2 - lon1)
    a = math.sin(dphi / 2) ** 2 + math.cos(phi1) * math.cos(phi2) * math.sin(dlam / 2) ** 2
    return R * 2 * math.atan2(math.sqrt(a), math.sqrt(1 - a))

def extract_prediction(parsed: Optional[Dict]) -> Tuple[Optional[float], Optional[float], Dict]:
    """Extract predicted coordinates and address fields from parsed VLM output."""
    if not parsed:
        return None, None, {}

    gps = parsed.get("gps") or {}
    lat = gps.get("lat") or gps.get("latitude")
    lon = gps.get("lon") or gps.get("longitude") or gps.get("lng")

    try:
        lat = float(lat) if lat is not None else None
        lon = float(lon) if lon is not None else None
    except (TypeError, ValueError):
        lat, lon = None, None

    if lat is not None and lon is not None:
        if not (-90 <= lat <= 90 and -180 <= lon <= 180):
            lat, lon = None, None

    loc = parsed.get("location") or {}
    addr = {
        "pred_country": str(loc.get("country") or ""),
        "pred_province": str(loc.get("province") or ""),
        "pred_prefecture": str(loc.get("prefecture") or ""),
        "pred_county": str(loc.get("county") or ""),
        "pred_township": str(loc.get("township") or ""),
        "pred_specific_site": str(loc.get("specific site") or ""),
        "pred_confidence": str(parsed.get("confidence") or ""),
        "pred_confidence_band": str(parsed.get("confidence_band") or ""),
        "pred_reasoning": str(parsed.get("reasoning") or "")[:500],
    }
    return lat, lon, addr

def _row_image_filename(row: Dict) -> str:
    """Extract an image filename from a CSV row, falling back to the URL basename."""
    fn = row.get("image_filename", "")
    if not fn:
        url = row.get("url", "")
        if url:
            fn = os.path.basename(url)
    return fn


async def process_single(
    row: Dict,
    img_dir: Path,
    raw_dir: Path,
    client: AsyncOpenAI,
    model: str,
    semaphore: asyncio.Semaphore,
) -> Dict:
    """Process one image and persist its raw per-image response record."""
    img_filename = _row_image_filename(row)
    img_path = img_dir / img_filename
    img_id = Path(img_filename).stem

    result: Dict[str, Any] = {
        "image_id": img_id,
        "image_filename": img_filename,
        # Ground truth
        "gt_lat": str(row.get("latitude") or ""),
        "gt_lon": str(row.get("longitude") or ""),
        "gt_province": str(row.get("province") or ""),
        "gt_prefecture": str(row.get("prefecture") or ""),
        "gt_county": str(row.get("county") or ""),
        "gt_township": str(row.get("township") or ""),
        "gt_specific_site": str(row.get("specific site") or ""),
        "pred_lat": "",
        "pred_lon": "",
        "distance_km": "",
        "pred_country": "",
        "pred_province": "",
        "pred_prefecture": "",
        "pred_county": "",
        "pred_township": "",
        "pred_specific_site": "",
        "pred_confidence": "",
        "pred_confidence_band": "",
        "pred_reasoning": "",
        "elapsed_sec": "",
        "tokens_in": "",
        "tokens_out": "",
        "tokens_total": "",
        "parse_success": "False",
        "error": "",
    }

    if not img_path.exists():
        result["error"] = f"Image not found: {img_path}"
        print(f"  [SKIP] {img_filename}: image not found")
        _save_raw(raw_dir, img_id, model, img_filename, None, "", {}, 0.0, result["error"])
        return result

    print(f"  [RUN]  {img_filename}")
    t0 = time.time()
    parsed, raw, usage = await query_vlm(client, model, str(img_path), semaphore)
    elapsed = time.time() - t0

    result["elapsed_sec"] = f"{elapsed:.3f}"
    result["tokens_in"] = str(usage.get("tokens_in", ""))
    result["tokens_out"] = str(usage.get("tokens_out", ""))
    result["tokens_total"] = str(usage.get("tokens_total", ""))

    if parsed is None:
        fr = usage.get("finish_reason")
        if fr == "length":
            err_msg = (f"VLM response was truncated (finish_reason=length, "
                       f"reasoning_tokens={usage.get('reasoning_tokens')})"
                       f" - reasoning tokens exhausted the output budget and content is empty")
        elif not (raw or ""):
            err_msg = "VLM call failed or returned an empty response"
        else:
            err_msg = "VLM response could not be parsed as JSON"
        result["error"] = err_msg
        _save_raw(raw_dir, img_id, model, img_filename, None, raw or "", usage, elapsed, err_msg)
        print(f"  [FAIL] {img_filename}: {err_msg} ({elapsed:.1f}s)")
        return result

    pred_lat, pred_lon, addr = extract_prediction(parsed)
    result.update(addr)
    result["parse_success"] = "True"

    if pred_lat is not None and pred_lon is not None:
        result["pred_lat"] = str(pred_lat)
        result["pred_lon"] = str(pred_lon)

        try:
            gt_lat = float(row.get("latitude") or 0)
            gt_lon = float(row.get("longitude") or 0)
        except (TypeError, ValueError):
            gt_lat, gt_lon = 0.0, 0.0

        if gt_lat != 0 and gt_lon != 0:
            dist = haversine_km(gt_lat, gt_lon, pred_lat, pred_lon)
            result["distance_km"] = str(round(dist, 3))
            print(
                f"  [OK]   {img_filename}: pred=({pred_lat:.4f},{pred_lon:.4f}) "
                f"dist={dist:.1f}km  tok={usage.get('tokens_in',0)}+{usage.get('tokens_out',0)} "
                f"({elapsed:.1f}s)"
            )
        else:
            print(
                f"  [OK]   {img_filename}: pred=({pred_lat:.4f},{pred_lon:.4f}) "
                f"no GT  tok={usage.get('tokens_in',0)}+{usage.get('tokens_out',0)} ({elapsed:.1f}s)"
            )
    else:
        result["error"] = "No valid GPS coordinates extracted (out of range or missing)"
        print(f"  [WARN] {img_filename}: no valid coordinates ({elapsed:.1f}s)")

    _save_raw(raw_dir, img_id, model, img_filename, parsed, raw or "", usage, elapsed, result.get("error", ""))
    return result


def _save_raw(
    raw_dir: Path,
    img_id: str,
    model: str,
    img_filename: str,
    parsed: Optional[Dict],
    raw_text: str,
    usage: Dict,
    elapsed: float,
    error: str,
) -> None:
    """Write one image response record to raw_dir/<image_id>.json."""
    raw_dir.mkdir(parents=True, exist_ok=True)
    record = {
        "image_id": img_id,
        "image_filename": img_filename,
        "model": model,
        "timestamp": datetime.datetime.utcnow().isoformat() + "Z",
        "elapsed_sec": round(elapsed, 3),
        "usage": usage,
        "raw_response": raw_text,
        "parsed_response": parsed,
        "error": error,
    }
    out_path = raw_dir / f"{img_id}.json"
    try:
        with open(out_path, "w", encoding="utf-8") as f:
            json.dump(record, f, ensure_ascii=False, indent=2)
    except Exception as e:
        print(f"  [WARN] Could not save raw record {out_path}: {e}")

def _model_slug(model: str) -> str:
    """Convert a provider model name into a filesystem-safe output directory name."""
    if ":" in model:
        model = model.split(":", 1)[0]
    if "/" in model:
        model = model.split("/", 1)[1]
    return re.sub(r"[^\w\-\.]", "_", model).strip("_")


def _load_existing_results(
    output_path: Path, raw_dir: Path, rows: List[Dict]
) -> Dict[str, Dict]:
    """Load successful resumed results from results.csv and raw JSON records."""
    existing: Dict[str, Dict] = {}

    if output_path.exists():
        try:
            with open(output_path, newline="", encoding="utf-8-sig") as f:
                for r in csv.DictReader(f):
                    fn = r.get("image_filename", "")
                    if fn and r.get("parse_success") == "True":
                        existing[fn] = r
        except Exception as e:
            print(f"[WARN] Could not read results.csv: {e}")

    for row in rows:
        fn = _row_image_filename(row)
        if fn in existing:
            continue

        img_id = Path(fn).stem
        raw_path = raw_dir / f"{img_id}.json"
        if raw_path.exists():
            try:
                with open(raw_path, "r", encoding="utf-8") as f:
                    raw_data = json.load(f)

                parsed = raw_data.get("parsed_response")
                err = raw_data.get("error") or ""

                if parsed and isinstance(parsed, dict) and not err:
                    pred_lat, pred_lon, addr = extract_prediction(parsed)

                    dist_str = ""
                    if pred_lat is not None and pred_lon is not None:
                        try:
                            gt_lat = float(row.get("latitude") or 0)
                            gt_lon = float(row.get("longitude") or 0)
                            if gt_lat != 0 and gt_lon != 0:
                                dist_str = str(round(haversine_km(gt_lat, gt_lon, pred_lat, pred_lon), 3))
                        except Exception:
                            pass

                    usage = raw_data.get("usage") or {}
                    r = {
                        "image_id": img_id,
                        "image_filename": fn,
                        "gt_lat": str(row.get("latitude") or ""),
                        "gt_lon": str(row.get("longitude") or ""),
                        "gt_province": str(row.get("province") or ""),
                        "gt_prefecture": str(row.get("prefecture") or ""),
                        "gt_county": str(row.get("county") or ""),
                        "gt_township": str(row.get("township") or ""),
                        "gt_specific_site": str(row.get("specific site") or ""),
                        "pred_lat": str(pred_lat) if pred_lat is not None else "",
                        "pred_lon": str(pred_lon) if pred_lon is not None else "",
                        "distance_km": dist_str,
                        "pred_country": addr.get("pred_country", ""),
                        "pred_province": addr.get("pred_province", ""),
                        "pred_prefecture": addr.get("pred_prefecture", ""),
                        "pred_county": addr.get("pred_county", ""),
                        "pred_township": addr.get("pred_township", ""),
                        "pred_specific_site": addr.get("pred_specific_site", ""),
                        "pred_confidence": addr.get("pred_confidence", ""),
                        "pred_confidence_band": addr.get("pred_confidence_band", ""),
                        "elapsed_sec": str(raw_data.get("elapsed_sec", "")),
                        "tokens_in": str(usage.get("tokens_in", "")),
                        "tokens_out": str(usage.get("tokens_out", "")),
                        "tokens_total": str(usage.get("tokens_total", "")),
                        "parse_success": "True",
                        "error": "",
                        "pred_reasoning": addr.get("pred_reasoning", ""),
                    }
                    existing[fn] = r
            except Exception as e:
                print(f"[WARN] Could not read raw JSON {raw_path}: {e}")

    return existing


async def run_baseline(
    model: str,
    data_csv: str,
    img_dir: str,
    out_base: str,
    limit: Optional[int],
    concurrency: int,
    skip_existing: bool,
) -> None:
    raw_base_url = os.environ.get("OPENAI_BASE_URL", "").rstrip("/")
    api_key = os.environ.get("OPENAI_API_KEY", "")

    if not raw_base_url:
        print("[ERROR] Environment variable OPENAI_BASE_URL is not set")
        sys.exit(1)
    if not api_key:
        print("[ERROR] Environment variable OPENAI_API_KEY is not set")
        sys.exit(1)

    if raw_base_url.endswith("/chat/completions"):
        raw_base_url = raw_base_url[: -len("/chat/completions")]

    if not re.search(r"/v\d+$", raw_base_url):
        api_base = raw_base_url + "/v1"
    else:
        api_base = raw_base_url

    slug = _model_slug(model)
    out_dir = Path(out_base) / slug
    raw_dir = out_dir / "raw"
    out_dir.mkdir(parents=True, exist_ok=True)
    raw_dir.mkdir(parents=True, exist_ok=True)
    output_path = out_dir / "results.csv"

    run_start_ts = datetime.datetime.now().isoformat()

    print(f"[CONFIG] API endpoint : {api_base}")
    print(f"[CONFIG] Model        : {model}")
    print(f"[CONFIG] Concurrency  : {concurrency}")
    print(f"[CONFIG] Output dir   : {out_dir.absolute()}")
    print(f"[CONFIG] Resume       : {'yes' if skip_existing else 'no'}")

    run_config = {
        "model": model,
        "api_base": api_base,
        "data_csv": str(Path(data_csv).absolute()),
        "img_dir": str(Path(img_dir).absolute()),
        "out_dir": str(out_dir.absolute()),
        "limit": limit,
        "concurrency": concurrency,
        "skip_existing": skip_existing,
        "run_start": run_start_ts,
    }
    with open(out_dir / "run_config.json", "w", encoding="utf-8") as f:
        json.dump(run_config, f, ensure_ascii=False, indent=2)

    client = AsyncOpenAI(api_key=api_key, base_url=api_base)
    semaphore = asyncio.Semaphore(concurrency)

    img_dir_path = Path(img_dir)
    with open(data_csv, newline="", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))

    if limit:
        rows = rows[:limit]

    print(f"[INFO] Loaded {len(rows)} records\n")

    fieldnames = [
        "image_id", "image_filename",
        "gt_lat", "gt_lon", "gt_province", "gt_prefecture", "gt_county", "gt_township", "gt_specific_site",
        "pred_lat", "pred_lon", "distance_km",
        "pred_country", "pred_province", "pred_prefecture", "pred_county",
        "pred_township", "pred_specific_site",
        "pred_confidence", "pred_confidence_band",
        "elapsed_sec", "tokens_in", "tokens_out", "tokens_total",
        "parse_success", "error", "pred_reasoning",
    ]

    existing: Dict[str, Dict] = {}
    if skip_existing:
        if output_path.exists():
            try:
                with open(output_path, newline="", encoding="utf-8-sig") as f:
                    for r in csv.DictReader(f):
                        fn = r.get("image_filename", "")
                        if fn and r.get("parse_success") == "True":
                            existing[fn] = r
            except Exception as e:
                print(f"[WARN] Could not read results.csv: {e}")
        
        for row in rows:
            fn = _row_image_filename(row)
            if fn in existing:
                continue
            
            img_id = Path(fn).stem
            raw_path = raw_dir / f"{img_id}.json"
            if raw_path.exists():
                try:
                    with open(raw_path, "r", encoding="utf-8") as f:
                        raw_data = json.load(f)
                    
                    parsed = raw_data.get("parsed_response")
                    err = raw_data.get("error") or ""
                    
                    if parsed and isinstance(parsed, dict) and not err:
                        pred_lat, pred_lon, addr = extract_prediction(parsed)
                        
                        dist_str = ""
                        if pred_lat is not None and pred_lon is not None:
                            try:
                                gt_lat = float(row.get("latitude") or 0)
                                gt_lon = float(row.get("longitude") or 0)
                                if gt_lat != 0 and gt_lon != 0:
                                    dist_str = str(round(haversine_km(gt_lat, gt_lon, pred_lat, pred_lon), 3))
                            except Exception:
                                pass
                        
                        usage = raw_data.get("usage") or {}
                        r = {
                            "image_id": img_id,
                            "image_filename": fn,
                            "gt_lat": str(row.get("latitude") or ""),
                            "gt_lon": str(row.get("longitude") or ""),
                            "gt_province": str(row.get("province") or ""),
                            "gt_prefecture": str(row.get("prefecture") or ""),
                            "gt_county": str(row.get("county") or ""),
                            "gt_township": str(row.get("township") or ""),
                            "gt_specific_site": str(row.get("specific site") or ""),
                            "pred_lat": str(pred_lat) if pred_lat is not None else "",
                            "pred_lon": str(pred_lon) if pred_lon is not None else "",
                            "distance_km": dist_str,
                            "pred_country": addr.get("pred_country", ""),
                            "pred_province": addr.get("pred_province", ""),
                            "pred_prefecture": addr.get("pred_prefecture", ""),
                            "pred_county": addr.get("pred_county", ""),
                            "pred_township": addr.get("pred_township", ""),
                            "pred_specific_site": addr.get("pred_specific_site", ""),
                            "pred_confidence": addr.get("pred_confidence", ""),
                            "pred_confidence_band": addr.get("pred_confidence_band", ""),
                            "elapsed_sec": str(raw_data.get("elapsed_sec", "")),
                            "tokens_in": str(usage.get("tokens_in", "")),
                            "tokens_out": str(usage.get("tokens_out", "")),
                            "tokens_total": str(usage.get("tokens_total", "")),
                            "parse_success": "True",
                            "error": "",
                            "pred_reasoning": addr.get("pred_reasoning", ""),
                        }
                        existing[fn] = r
                except Exception as e:
                    print(f"[WARN] Could not read raw JSON {raw_path}: {e}")

        if existing:
            print(f"[RESUME] Found {len(existing)} successful existing results; skipping them")

    results_map: Dict[str, Dict] = dict(existing)
    tasks = []
    for row in rows:
        fn = _row_image_filename(row)
        if fn in existing:
            continue
        tasks.append(process_single(row, img_dir_path, raw_dir, client, model, semaphore))

    print(f"[INFO] New records to process: {len(tasks)} (skipping {len(existing)} existing results)\n")

    def save_csv_snapshot():
        ordered = []
        for r_row in rows:
            r_fn = r_row.get("image_filename", "")
            if r_fn in results_map:
                ordered.append(results_map[r_fn])
        temp_output = output_path.with_suffix(".tmp.csv")
        try:
            with open(temp_output, "w", newline="", encoding="utf-8-sig") as f:
                writer = csv.DictWriter(f, fieldnames=fieldnames, extrasaction="ignore")
                writer.writeheader()
                writer.writerows(ordered)
            if temp_output.exists():
                if output_path.exists():
                    output_path.unlink()
                temp_output.rename(output_path)
        except Exception as e:
            print(f"[WARN] Could not write CSV snapshot: {e}")

    if existing:
        save_csv_snapshot()

    if tasks:
        for future in asyncio.as_completed(tasks):
            try:
                res = await future
                fn = res.get("image_filename", "")
                if not fn:
                    continue
                results_map[fn] = res
                save_csv_snapshot()
            except Exception as e:
                print(f"[ERROR] Task execution failed: {e}")

    final_ordered = []
    for row in rows:
        fn = _row_image_filename(row)
        if fn in results_map:
            final_ordered.append(results_map[fn])

    save_csv_snapshot()

    print(f"\n[DONE] results.csv  -> {output_path.absolute()}")
    print(f"[DONE] raw JSON     -> {raw_dir.absolute()} ({len([p for p in raw_dir.glob('*.json')])} files)")

    stats = print_statistics(final_ordered, model)
    stats["run_start"] = run_start_ts
    stats["run_end"] = datetime.datetime.now().isoformat()
    stats["model"] = model
    stats["total_rows"] = len(rows)
    with open(out_dir / "stats.json", "w", encoding="utf-8") as f:
        json.dump(stats, f, ensure_ascii=False, indent=2)
    print(f"[DONE] stats.json   -> {(out_dir / 'stats.json').absolute()}")

def print_statistics(results: List[Dict], model: str = "") -> Dict[str, Any]:
    """Print and return Haversine distance, token, and runtime summary statistics."""
    dists = []
    for r in results:
        d = r.get("distance_km")
        if d and d != "":
            try:
                dists.append(float(d))
            except (TypeError, ValueError):
                pass

    tok_in_list, tok_out_list, elapsed_list = [], [], []
    for r in results:
        for lst, key in [(tok_in_list, "tokens_in"), (tok_out_list, "tokens_out"), (elapsed_list, "elapsed_sec")]:
            v = r.get(key)
            if v and v != "":
                try:
                    lst.append(float(v))
                except (TypeError, ValueError):
                    pass

    total = len(results)
    parsed_ok = sum(1 for r in results if r.get("parse_success") == "True")
    has_gps = len(dists)

    print()
    print("=" * 62)
    print(f"  Baseline statistics  [{model}]")
    print("=" * 62)
    print(f"  Total samples        : {total}")
    print(f"  JSON parse success   : {parsed_ok}  ({parsed_ok / total * 100:.1f}%)")
    print(f"  Valid GPS + GT       : {has_gps}")

    if tok_in_list:
        print(f"\n  Input tokens total   : {int(sum(tok_in_list))}  (mean {sum(tok_in_list)/len(tok_in_list):.0f}/image)")
    if tok_out_list:
        print(f"  Output tokens total  : {int(sum(tok_out_list))}  (mean {sum(tok_out_list)/len(tok_out_list):.0f}/image)")
    if elapsed_list:
        print(f"  Runtime total        : {sum(elapsed_list):.1f}s  (mean {sum(elapsed_list)/len(elapsed_list):.1f}s/image)")

    stats: Dict[str, Any] = {
        "total": total,
        "parse_success": parsed_ok,
        "parse_success_rate": round(parsed_ok / total, 4) if total else 0,
        "has_gps_and_gt": has_gps,
        "tokens_in_total": int(sum(tok_in_list)),
        "tokens_out_total": int(sum(tok_out_list)),
        "tokens_in_mean": round(sum(tok_in_list) / len(tok_in_list), 1) if tok_in_list else None,
        "tokens_out_mean": round(sum(tok_out_list) / len(tok_out_list), 1) if tok_out_list else None,
        "elapsed_total_sec": round(sum(elapsed_list), 2) if elapsed_list else None,
        "elapsed_mean_sec": round(sum(elapsed_list) / len(elapsed_list), 2) if elapsed_list else None,
        "distance_thresholds": {},
    }

    if dists:
        dists_sorted = sorted(dists)
        n = len(dists_sorted)
        mean_d = sum(dists_sorted) / n
        median_d = dists_sorted[n // 2]

        stats["distance_mean_km"] = round(mean_d, 2)
        stats["distance_median_km"] = round(median_d, 2)
        stats["distance_min_km"] = round(dists_sorted[0], 2)
        stats["distance_max_km"] = round(dists_sorted[-1], 2)

        print(f"\n  Mean error           : {mean_d:.1f} km")
        print(f"  Median error         : {median_d:.1f} km")
        print(f"  Min error            : {dists_sorted[0]:.1f} km")
        print(f"  Max error            : {dists_sorted[-1]:.1f} km")
        print()
        print(f"  {'Threshold':<12} {'Hits':<10} {'Hit rate'}")
        print(f"  {'-' * 36}")
        for th in [1, 25, 200, 750, 2500]:
            cnt = sum(1 for d in dists_sorted if d <= th)
            pct = cnt / n * 100
            stats["distance_thresholds"][f"within_{th}km"] = {"count": cnt, "rate": round(pct / 100, 4)}
            print(f"  <= {th:<9} {cnt:<10} {pct:.1f}%")
    else:
        print("\n  [WARN] No valid distance data available for statistics")

    print("=" * 62)
    return stats

def main():
    parser = argparse.ArgumentParser(
        description="VLM one-shot geolocation baseline for comparison with the main pipeline",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Output layout:
  results/<model_name>/
      results.csv       Summary CSV with distance, token, and runtime fields
      stats.json        Aggregate statistics
      run_config.json   Run configuration
      raw/<img_id>.json Per-image raw response, tokens, and runtime

Examples:
  python baseline_vlm.py --model gpt-4o
  python baseline_vlm.py --model qwen-vl-max --limit 10 --concurrency 2
  python baseline_vlm.py -m gpt-4o-mini --out-dir results/benchmark_round2
        """,
    )
    parser.add_argument(
        "--model", "-m",
        default=None,
        help="VLM model name, e.g. gpt-4o or qwen-vl-max. If omitted, prompt interactively.",
    )
    parser.add_argument(
        "--data", "-d",
        default="benchmark/GeoVerdict-Bench/GeoVerdict-Bench.csv",
        help="Benchmark ground-truth CSV path (default: benchmark/GeoVerdict-Bench/GeoVerdict-Bench.csv).",
    )
    parser.add_argument(
        "--img-dir", "-i",
        default="benchmark/GeoVerdict-Bench/images",
        help="Image directory (default: benchmark/GeoVerdict-Bench/images).",
    )
    parser.add_argument(
        "--out-dir", "-o",
        default="results",
        help="Output root directory (default: results); writes to <out-dir>/<model_slug>/.",
    )
    parser.add_argument(
        "--limit", "-n",
        type=int,
        default=None,
        help="Process only the first N records for debugging or quick checks.",
    )
    parser.add_argument(
        "--concurrency", "-c",
        type=int,
        default=16,
        help="Number of concurrent requests (default: 16).",
    )
    parser.add_argument(
        "--no-resume",
        action="store_true",
        help="Disable resume mode and reprocess all samples.",
    )

    args = parser.parse_args()

    model = args.model
    if not model:
        try:
            model = input("Enter model name, e.g. gpt-4o or qwen-vl-max: ").strip()
        except (EOFError, KeyboardInterrupt):
            print("\nCanceled")
            sys.exit(0)
    if not model:
        print("[ERROR] Model name was not specified")
        sys.exit(1)

    if not Path(args.data).exists():
        print(f"[ERROR] Data file does not exist: {args.data}")
        sys.exit(1)
    if not Path(args.img_dir).exists():
        print(f"[ERROR] Image directory does not exist: {args.img_dir}")
        sys.exit(1)

    asyncio.run(
        run_baseline(
            model=model,
            data_csv=args.data,
            img_dir=args.img_dir,
            out_base=args.out_dir,
            limit=args.limit,
            concurrency=args.concurrency,
            skip_existing=not args.no_resume,
        )
    )


if __name__ == "__main__":
    main()

