"""Summarize MAPBench-V2-100 predictions with a fixed denominator.

This script corresponds to the main paper's transfer-evaluation paragraph and
the supplementary Additional Results MAPBench-V2 table. Rows absent from the
fixed sample, invalid coordinates, and failed predictions remain in the
denominator and count as misses.
"""

from __future__ import annotations

import argparse
import csv
import json
import math
from pathlib import Path
from typing import Any


ROOT = Path(__file__).resolve().parent.parent
THRESHOLDS = (1, 25, 200, 750, 2500)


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


def normalize_id(value: Any) -> str:
    return Path(str(value or "").strip()).stem


def first_value(row: dict[str, Any], names: tuple[str, ...]) -> str:
    for name in names:
        value = row.get(name)
        if value is not None and str(value).strip():
            return str(value).strip()
    return ""


def load_dataset(path: Path) -> dict[str, tuple[float, float]]:
    result = {}
    for row in read_csv(path):
        image_id = normalize_id(row["image_filename"])
        result[image_id] = (float(row["latitude"]), float(row["longitude"]))
    if len(result) != 100:
        raise ValueError(f"Expected fixed MAPBench sample size 100, found {len(result)}")
    return result


def load_rows(path: Path) -> list[dict[str, Any]]:
    if path.suffix.lower() == ".csv":
        return read_csv(path)
    payload = json.loads(path.read_text(encoding="utf-8"))
    if isinstance(payload, list):
        return [row for row in payload if isinstance(row, dict)]
    for key in ("predictions", "results", "rows"):
        value = payload.get(key) if isinstance(payload, dict) else None
        if isinstance(value, list):
            return [row for row in value if isinstance(row, dict)]
    raise ValueError(f"Unsupported per-image JSON structure: {path}")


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


def row_distance(
    row: dict[str, Any],
    ground_truth: tuple[float, float],
) -> float | None:
    distance = first_value(row, ("distance_km", "error_km", "geodesic_error_km"))
    if distance:
        try:
            value = float(distance)
            return value if math.isfinite(value) and value >= 0 else None
        except ValueError:
            return None

    latitude = first_value(
        row,
        ("pred_lat", "predicted_lat", "pred_latitude", "latitude"),
    )
    longitude = first_value(
        row,
        ("pred_lon", "predicted_lon", "pred_longitude", "longitude"),
    )
    try:
        pred_latitude, pred_longitude = float(latitude), float(longitude)
    except ValueError:
        return None
    if not (
        math.isfinite(pred_latitude)
        and math.isfinite(pred_longitude)
        and -90 <= pred_latitude <= 90
        and -180 <= pred_longitude <= 180
    ):
        return None
    return haversine_km(
        ground_truth[0], ground_truth[1], pred_latitude, pred_longitude
    )


def summarize(
    label: str,
    path: Path,
    dataset: dict[str, tuple[float, float]],
) -> dict[str, Any]:
    rows = load_rows(path)
    by_image: dict[str, dict[str, Any]] = {}
    duplicates: list[str] = []
    for row in rows:
        image = first_value(
            row,
            ("image_id", "IMG_ID", "image_filename", "image_name", "id"),
        )
        image_id = normalize_id(image)
        if not image_id or image_id not in dataset:
            continue
        if image_id in by_image:
            duplicates.append(image_id)
        by_image[image_id] = row
    if duplicates:
        raise ValueError(
            f"{label}: duplicate predictions for {sorted(set(duplicates))[:10]}"
        )

    distances = {
        image_id: (
            row_distance(by_image[image_id], coordinates)
            if image_id in by_image
            else None
        )
        for image_id, coordinates in dataset.items()
    }
    valid = [value for value in distances.values() if value is not None]
    hit_counts = {
        str(threshold): sum(
            value is not None and value <= threshold for value in distances.values()
        )
        for threshold in THRESHOLDS
    }
    return {
        "input_file": str(path.relative_to(ROOT)) if path.is_relative_to(ROOT) else str(path),
        "sample_size": len(dataset),
        "input_rows_for_sample": len(by_image),
        "valid_distances": len(valid),
        "missing_or_invalid_predictions": len(dataset) - len(valid),
        "hit_counts": hit_counts,
        "accuracy_percent": {
            key: round(value / len(dataset) * 100.0, 10)
            for key, value in hit_counts.items()
        },
        "missing_image_ids": sorted(
            image_id for image_id, value in distances.items() if value is None
        ),
    }


def parse_prediction(value: str) -> tuple[str, Path]:
    if "=" not in value:
        raise argparse.ArgumentTypeError("Use NAME=PATH")
    name, raw_path = value.split("=", 1)
    return name.strip(), _resolve(raw_path)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--prediction",
        action="append",
        default=[],
        metavar="NAME=PATH",
        help="Per-image CSV or JSON input; repeat for multiple methods.",
    )
    parser.add_argument("--dataset", help="MAPBench-V2-100.csv dataset path")
    parser.add_argument("--output", help="Output JSON path")
    args = parser.parse_args()

    prediction_files: dict[str, Path] = {}
    for value in args.prediction:
        name, path = parse_prediction(value)
        prediction_files[name] = path

    if not prediction_files:
        while True:
            raw = input("Prediction (NAME=PATH, empty to stop): ").strip()
            if not raw:
                break
            name, path = parse_prediction(raw)
            prediction_files[name] = path

    if not prediction_files:
        raise SystemExit("At least one prediction file is required")

    dataset_path = (
        _resolve(args.dataset) if args.dataset else _resolve(_prompt("dataset CSV path"))
    )
    output_path = (
        _resolve(args.output) if args.output else _resolve(_prompt("Output JSON path"))
    )

    dataset = load_dataset(dataset_path)
    methods = {}
    for label, path in prediction_files.items():
        if not path.is_file():
            raise FileNotFoundError(f"{label}: {path}")
        methods[label] = summarize(label, path, dataset)

    output = {
        "schema_version": 1,
        "dataset": "MAPBench-V2-test fixed N=100 sample",
        "thresholds_km": list(THRESHOLDS),
        "denominator_policy": (
            "Fixed N=100; missing and invalid predictions count as misses."
        ),
        "methods": methods,
    }
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(output, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(output, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
