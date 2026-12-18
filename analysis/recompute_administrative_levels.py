"""Recompute province, prefecture, and county accuracy from saved predictions.

This script corresponds to the supplementary Accuracy by Administrative Level
table. It re-resolves prediction coordinates through the saved
reverse-geocoding cache, aligns direct-administered municipalities to the
benchmark hierarchy, and rebuilds the audit and summary tables.

No credential is read from a file.  By default the command is fully offline
and fails if a coordinate is absent from the cache.  To fill missing cache
entries explicitly pass ``--allow-network`` and provide ``AMAP_API_KEY`` in the
runtime environment.
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import os
import time
import urllib.parse
import urllib.request
from collections import Counter
from pathlib import Path
from typing import Any


ROOT = Path(__file__).resolve().parent.parent
DIRECT_ADMIN_REGIONS = {"北京市", "上海市", "天津市", "重庆市"}


def _resolve(p: str) -> Path:
    path = Path(p)
    return path if path.is_absolute() else ROOT / path


def _prompt(prompt: str) -> str:
    raw = input(f"{prompt}: ").strip()
    if not raw:
        raise SystemExit("Path cannot be empty")
    return raw


def read_csv(path: Path) -> list[dict[str, str]]:
    with path.open("r", encoding="utf-8-sig", newline="") as handle:
        return list(csv.DictReader(handle))


def write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    if not rows:
        raise ValueError(f"Refusing to write empty CSV: {path}")
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    with temporary.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    temporary.replace(path)


def write_json(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(
        json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    temporary.replace(path)


def normalize_id(value: str) -> str:
    return Path(str(value or "").strip()).stem


def load_ground_truth(dataset: Path) -> dict[str, dict[str, str]]:
    result = {}
    for row in read_csv(dataset):
        result[normalize_id(row["url"])] = {
            "state": row["province"].strip(),
            "city": row["prefecture"].strip(),
            "county": row["county"].strip(),
        }
    if len(result) != 400:
        raise ValueError(f"Expected 400 benchmark labels, found {len(result)}")
    return result


def coordinate(value: str) -> float | None:
    try:
        parsed = float(str(value or "").strip())
    except ValueError:
        return None
    return parsed if math.isfinite(parsed) else None


def cache_key(latitude: float, longitude: float) -> str:
    return f"{latitude:.7f},{longitude:.7f}"


def parse_amap_component(component: dict[str, Any]) -> dict[str, str]:
    city_value = component.get("city")
    return {
        "status": "ok",
        "state": str(component.get("province") or ""),
        "city": "" if isinstance(city_value, list) else str(city_value or ""),
        "county": str(component.get("district") or ""),
        "adcode": str(component.get("adcode") or ""),
    }


def reverse_geocode_batch(
    coordinates: list[tuple[str, tuple[float, float]]],
    api_key: str,
) -> dict[str, dict[str, str]]:
    params = urllib.parse.urlencode(
        {
            "key": api_key,
            "location": "|".join(
                f"{longitude:.7f},{latitude:.7f}"
                for _, (latitude, longitude) in coordinates
            ),
            "batch": "true",
            "extensions": "base",
            "radius": 1000,
            "roadlevel": 0,
        }
    )
    url = f"https://restapi.amap.com/v3/geocode/regeo?{params}"
    last_error = ""
    for attempt in range(5):
        try:
            with urllib.request.urlopen(url, timeout=30) as response:
                payload = json.load(response)
            if payload.get("status") == "1":
                results = payload.get("regeocodes") or []
                if len(results) != len(coordinates):
                    raise RuntimeError(
                        f"Expected {len(coordinates)} reverse results, got {len(results)}"
                    )
                return {
                    key: parse_amap_component(
                        (result or {}).get("addressComponent") or {}
                    )
                    for (key, _), result in zip(coordinates, results)
                }
            last_error = f"{payload.get('infocode')}: {payload.get('info')}"
        except Exception as exc:
            last_error = repr(exc)
        time.sleep(1.5 * (attempt + 1))
    raise RuntimeError(
        f"AMap reverse geocoding failed for a batch of {len(coordinates)}: "
        f"{last_error}"
    )


def ensure_cache(
    rows: list[dict[str, str]],
    cache: dict[str, dict[str, Any]],
    *,
    allow_network: bool,
) -> dict[str, dict[str, Any]]:
    coordinates: dict[str, tuple[float, float]] = {}
    for row in rows:
        latitude, longitude = coordinate(row["pred_lat"]), coordinate(row["pred_lon"])
        if latitude is None or longitude is None:
            continue
        coordinates[cache_key(latitude, longitude)] = (latitude, longitude)
    missing = sorted(
        (key, value)
        for key, value in coordinates.items()
        if key not in cache or (cache.get(key) or {}).get("status") == "error"
    )
    if not missing:
        return cache
    if not allow_network:
        raise RuntimeError(
            f"{len(missing)} coordinates are absent from the saved cache. "
            "Rerun with --allow-network and AMAP_API_KEY to fill them."
        )
    api_key = os.getenv("AMAP_API_KEY", "").strip()
    if not api_key:
        raise RuntimeError("--allow-network requires AMAP_API_KEY")
    for start in range(0, len(missing), 20):
        cache.update(reverse_geocode_batch(missing[start : start + 20], api_key))
    return cache


def align_hierarchy(reverse: dict[str, Any]) -> dict[str, str]:
    state = str(reverse.get("state") or "")
    city = str(reverse.get("city") or "")
    county = str(reverse.get("county") or "")
    if city == "[]":
        city = ""
    if state in DIRECT_ADMIN_REGIONS and not city:
        if state == "重庆市" and county.endswith("县"):
            city = "重庆郊县"
        else:
            city = county
            county = ""
    return {
        "state": state,
        "city": city,
        "county": county,
        "adcode": str(reverse.get("adcode") or ""),
    }


def validate_input(
    rows: list[dict[str, str]], ground_truth: dict[str, dict[str, str]]
) -> None:
    seen: set[tuple[str, str]] = set()
    counts = Counter()
    for row in rows:
        pair = (row["method_key"], row["image_id"])
        if pair in seen:
            raise ValueError(f"Duplicate method/image pair: {pair}")
        seen.add(pair)
        counts[row["method_key"]] += 1
        if row["image_id"] not in ground_truth:
            raise ValueError(f"Unknown image id: {row['image_id']}")
    invalid = {method: count for method, count in counts.items() if count != 400}
    if invalid:
        raise ValueError(f"Each method must contain 400 rows: {invalid}")


def recompute(
    rows: list[dict[str, str]],
    cache: dict[str, dict[str, Any]],
    ground_truth: dict[str, dict[str, str]],
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    audit_rows: list[dict[str, Any]] = []
    methods: dict[str, dict[str, Any]] = {}
    for row in rows:
        image_id = row["image_id"]
        method_key = row["method_key"]
        gt = ground_truth[image_id]
        latitude, longitude = coordinate(row["pred_lat"]), coordinate(row["pred_lon"])
        if latitude is None or longitude is None:
            reverse = {"status": "missing_coordinate"}
            aligned = {"state": "", "city": "", "county": "", "adcode": ""}
        else:
            reverse = cache[cache_key(latitude, longitude)]
            aligned = align_hierarchy(reverse)
        province_match = aligned["state"] == gt["state"]
        prefecture_match = bool(gt["city"]) and aligned["city"] == gt["city"]
        county_match = bool(gt["county"]) and aligned["county"] == gt["county"]
        audit_rows.append(
            {
                "method_key": method_key,
                "method": row["method"],
                "image_id": image_id,
                "pred_lat": row["pred_lat"],
                "pred_lon": row["pred_lon"],
                "reverse_status": reverse["status"],
                "reported_state": row.get("reported_state", ""),
                "reported_city": row.get("reported_city", ""),
                "reported_county": row.get("reported_county", ""),
                "reverse_state": aligned["state"],
                "reverse_city": aligned["city"],
                "reverse_county": aligned["county"],
                "reverse_adcode": aligned["adcode"],
                "gt_state": gt["state"],
                "gt_city": gt["city"],
                "gt_county": gt["county"],
                "province_match": province_match,
                "prefecture_match": prefecture_match,
                "county_match": county_match,
            }
        )
        state = methods.setdefault(
            method_key,
            {
                "method_key": method_key,
                "method": row["method"],
                "province_hits": 0,
                "prefecture_hits": 0,
                "county_hits": 0,
            },
        )
        state["province_hits"] += int(province_match)
        state["prefecture_hits"] += int(prefecture_match)
        state["county_hits"] += int(county_match)

    province_denominator = len(ground_truth)
    prefecture_denominator = sum(bool(gt["city"]) for gt in ground_truth.values())
    county_denominator = sum(bool(gt["county"]) for gt in ground_truth.values())
    summary_rows = []
    for method_key in dict.fromkeys(row["method_key"] for row in rows):
        state = methods[method_key]
        summary_rows.append(
            {
                "method_key": method_key,
                "method": state["method"],
                "province_hits": state["province_hits"],
                "province_denominator": province_denominator,
                "province_accuracy_percent": (
                    100 * state["province_hits"] / province_denominator
                ),
                "prefecture_hits": state["prefecture_hits"],
                "prefecture_denominator": prefecture_denominator,
                "prefecture_accuracy_percent": (
                    100 * state["prefecture_hits"] / prefecture_denominator
                ),
                "county_hits": state["county_hits"],
                "county_denominator": county_denominator,
                "county_accuracy_percent": (
                    100 * state["county_hits"] / county_denominator
                ),
            }
        )
    return audit_rows, summary_rows


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", help="GeoVerdict-Bench.csv dataset path")
    parser.add_argument("--input-audit", help="per-image audit CSV path")
    parser.add_argument("--cache", help="reverse geocode cache JSON path")
    parser.add_argument("--output-dir", help="output directory")
    parser.add_argument(
        "--allow-network",
        action="store_true",
        help="Fill missing cache entries using AMAP_API_KEY from the environment.",
    )
    args = parser.parse_args()

    dataset = _resolve(args.dataset) if args.dataset else _resolve(_prompt("dataset CSV path"))
    input_audit = (
        _resolve(args.input_audit) if args.input_audit else _resolve(_prompt("per-image audit CSV path"))
    )
    cache_path = (
        _resolve(args.cache) if args.cache else _resolve(_prompt("reverse geocode cache JSON path"))
    )
    output_dir = (
        _resolve(args.output_dir) if args.output_dir else _resolve(_prompt("output directory"))
    )

    rows = read_csv(input_audit)
    ground_truth = load_ground_truth(dataset)
    validate_input(rows, ground_truth)
    cache = json.loads(cache_path.read_text(encoding="utf-8"))
    cache = ensure_cache(rows, cache, allow_network=args.allow_network)
    audit_rows, summary_rows = recompute(rows, cache, ground_truth)

    write_csv(output_dir / "audit.csv", audit_rows)
    write_csv(output_dir / "summary.csv", summary_rows)
    write_json(output_dir / "reverse_geocode_cache.json", cache)
    print(
        json.dumps(
            {
                "methods": len(summary_rows),
                "audit_rows": len(audit_rows),
                "province_denominator": summary_rows[0]["province_denominator"],
                "prefecture_denominator": summary_rows[0][
                    "prefecture_denominator"
                ],
                "county_denominator": summary_rows[0]["county_denominator"],
                "output_dir": str(output_dir),
            },
            ensure_ascii=False,
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
