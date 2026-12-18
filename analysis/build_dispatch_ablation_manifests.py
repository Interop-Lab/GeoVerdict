"""Build canonical summaries for dispatch-layer ablations.

This script corresponds to the supplementary Additional Results dispatch-layer
ablation table, covering the no-Audit and random-legal-Supervisor controls.
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import re
from pathlib import Path
from typing import Any


ROOT = Path(__file__).resolve().parent.parent


def _resolve(p: str) -> Path:
    path = Path(p)
    return path if path.is_absolute() else ROOT / path


def _prompt(prompt: str) -> str:
    raw = input(f"{prompt}: ").strip()
    if not raw:
        raise SystemExit("Path cannot be empty")
    return raw


def haversine_km(
    latitude_1: float,
    longitude_1: float,
    latitude_2: float,
    longitude_2: float,
) -> float:
    radius = 6371.0088
    phi_1, phi_2 = math.radians(latitude_1), math.radians(latitude_2)
    delta_phi = math.radians(latitude_2 - latitude_1)
    delta_lambda = math.radians(longitude_2 - longitude_1)
    value = (
        math.sin(delta_phi / 2) ** 2
        + math.cos(phi_1) * math.cos(phi_2) * math.sin(delta_lambda / 2) ** 2
    )
    return 2 * radius * math.asin(min(1.0, math.sqrt(value)))


def load_ground_truth(dataset: Path) -> dict[str, tuple[float, float]]:
    with dataset.open("r", encoding="utf-8-sig", newline="") as handle:
        rows = list(csv.DictReader(handle))
    ground_truth = {
        Path(row["url"]).stem: (
            float(row["latitude"]),
            float(row["longitude"]),
        )
        for row in rows
    }
    if len(ground_truth) != 400:
        raise ValueError(f"Expected 400 benchmark images, found {len(ground_truth)}")
    return ground_truth


def numeric_gps(result: dict[str, Any]) -> tuple[float, float]:
    gps = (
        ((result.get("results") or {}).get("final_location") or {}).get("gps")
        or {}
    )
    latitude, longitude = gps.get("lat"), gps.get("lon")
    if not (
        isinstance(latitude, (int, float))
        and isinstance(longitude, (int, float))
        and math.isfinite(latitude)
        and math.isfinite(longitude)
        and -90 <= latitude <= 90
        and -180 <= longitude <= 180
    ):
        raise ValueError("Result has no valid final GPS prediction")
    return float(latitude), float(longitude)


def validate_protocol(
    result: dict[str, Any],
    *,
    variant: str,
    expected_decider: str,
) -> None:
    metadata = result.get("metadata") or {}
    if (
        metadata.get("experiment_variant") != variant
        or metadata.get("vision_target_parts") != 5
        or metadata.get("total_segments") != 5
    ):
        raise ValueError("Result metadata does not match the ablation contract")
    decisions = (result.get("results") or {}).get("supervisor_decisions") or []
    if not decisions:
        raise ValueError("Result has no saved Supervisor decisions")
    for decision in decisions:
        pair = (decision.get("decided_by"), decision.get("chosen_by"))
        if pair == (expected_decider, expected_decider):
            continue
        raise ValueError(f"Unexpected decision provenance: {pair!r}")


def run_timestamp(run_id: str) -> str:
    match = re.search(r"_run_(\d+)", run_id)
    return match.group(1) if match else ""


def total_tokens(metadata: dict[str, Any]) -> int:
    totals = (metadata.get("token_usage") or {}).get("totals") or {}
    return int(totals.get("total_tokens") or 0)


def build_manifest(
    variant: str,
    expected_decider: str,
    ground_truth: dict[str, tuple[float, float]],
    runs_root: Path,
) -> list[dict[str, Any]]:
    result_root = runs_root / variant
    rows: list[dict[str, Any]] = []
    seen: set[str] = set()
    for result_path in sorted(result_root.glob("*/result.json")):
        result = json.loads(result_path.read_text(encoding="utf-8"))
        validate_protocol(
            result,
            variant=variant,
            expected_decider=expected_decider,
        )
        image_id = str(result.get("IMG_ID") or "")
        if image_id not in ground_truth:
            raise ValueError(f"Unknown benchmark image in {result_path}: {image_id!r}")
        if image_id in seen:
            raise ValueError(f"Duplicate completed result for {image_id}")
        seen.add(image_id)
        pred_latitude, pred_longitude = numeric_gps(result)
        true_latitude, true_longitude = ground_truth[image_id]
        metadata = result.get("metadata") or {}
        rows.append(
            {
                "image_id": image_id,
                "run_id": result_path.parent.name,
                "inclusion_rule": "all_protocol_valid_completed_runs",
                "distance_km": f"{haversine_km(true_latitude, true_longitude, pred_latitude, pred_longitude):.6f}",
                "tokens": total_tokens(metadata),
                "run_timestamp": run_timestamp(result_path.parent.name),
                "distance_source": "final_location.gps",
            }
        )
    if seen != set(ground_truth):
        missing = sorted(set(ground_truth) - seen)
        raise ValueError(
            f"{variant}: expected 400 unique completed results, found {len(seen)}; "
            f"missing={missing[:10]}"
        )
    return sorted(rows, key=lambda row: row["image_id"])


def write_manifest(output_dir: Path, variant: str, rows: list[dict[str, Any]]) -> Path:
    output = output_dir / variant / "run_manifest.csv"
    fieldnames = [
        "image_id",
        "run_id",
        "inclusion_rule",
        "distance_km",
        "tokens",
        "run_timestamp",
        "distance_source",
    ]
    with output.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)
    return output


def _parse_variant(spec: str) -> tuple[str, str]:
    parts = spec.split("=", 1)
    if len(parts) != 2:
        raise SystemExit(
            f"Invalid --variant format: {spec!r} (use VARIANT=EXPECTED_DECIDER)"
        )
    return parts[0], parts[1]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", help="GeoVerdict-Bench.csv dataset path")
    parser.add_argument("--runs-root", help="run directory root")
    parser.add_argument(
        "--variant",
        action="append",
        default=[],
        metavar="VARIANT=EXPECTED_DECIDER",
        help="Ablation variant as VARIANT=EXPECTED_DECIDER. Repeatable.",
    )
    parser.add_argument("--output-dir", help="output directory for per-variant manifests")
    args = parser.parse_args()

    dataset = _resolve(args.dataset) if args.dataset else _resolve(_prompt("dataset CSV path"))
    runs_root = (
        _resolve(args.runs_root) if args.runs_root else _resolve(_prompt("run directory root"))
    )
    output_dir = (
        _resolve(args.output_dir)
        if args.output_dir
        else _resolve(_prompt("output directory"))
    )

    variants: dict[str, str] = {}
    for spec in args.variant:
        label, decider = _parse_variant(spec)
        variants[label] = decider

    if not variants:
        while True:
            raw = input("Variant (VARIANT=EXPECTED_DECIDER, empty to stop): ").strip()
            if not raw:
                break
            label, decider = _parse_variant(raw)
            variants[label] = decider

    if not variants:
        raise SystemExit("At least one variant is required")

    ground_truth = load_ground_truth(dataset)
    for variant, expected_decider in variants.items():
        rows = build_manifest(variant, expected_decider, ground_truth, runs_root)
        output = write_manifest(output_dir, variant, rows)
        print(f"{variant}: {len(rows)} rows -> {output}")


if __name__ == "__main__":
    main()
