"""Recompute aggregate table metrics reported in the paper.

This script corresponds to the main paper's Main Results and Ablation Study
tables, plus supplementary Additional Results tables for region budgets and
MAPBench-V2 transfer. All reported accuracies use the fixed thresholds 1, 25,
200, 750, and 2500 km, with missing predictions kept in the denominator.
"""

from __future__ import annotations

import argparse
import csv
import json
import math
from pathlib import Path
from typing import Any


ROOT = Path(__file__).resolve().parent.parent
THRESHOLDS_KM = (1, 25, 200, 750, 2500)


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


def finite_distance(value: str | None) -> float | None:
    try:
        distance = float(value or "")
    except (TypeError, ValueError):
        return None
    return distance if math.isfinite(distance) and distance >= 0 else None


def summarize(
    rows: list[dict[str, str]],
    *,
    denominator: int | None = None,
    distance_column: str = "distance_km",
) -> dict[str, Any]:
    total = denominator if denominator is not None else len(rows)
    distances = [finite_distance(row.get(distance_column)) for row in rows]
    valid = [distance for distance in distances if distance is not None]
    hits = {
        str(threshold): sum(distance <= threshold for distance in valid)
        for threshold in THRESHOLDS_KM
    }
    return {
        "sample_size": total,
        "available_distances": len(valid),
        "missing_predictions": total - len(valid),
        "hit_counts": hits,
        "accuracy_percent": {
            str(threshold): round(100 * hits[str(threshold)] / total, 4)
            for threshold in THRESHOLDS_KM
        },
    }


def baseline_metrics(baselines: dict[str, Path]) -> dict[str, Any]:
    return {
        label: summarize(read_csv(path)) for label, path in baselines.items()
    }


def benchmark_metrics(
    benchmark_manifest: Path,
    ablations: dict[str, Path],
) -> dict[str, Any]:
    groups: dict[str, Path] = {
        "GeoVerdict (qwen3.6-35b-a3b, K=5)": benchmark_manifest,
    }
    groups.update(ablations)
    return {label: summarize(read_csv(path)) for label, path in groups.items()}


def slice_budget_metrics(slice_budgets: dict[str, Path]) -> dict[str, Any]:
    return {
        label: summarize(read_csv(path))
        for label, path in slice_budgets.items()
    }


def mapbench_metrics(
    geoverdict_qwen: Path,
    geoverdict_doubao: Path,
) -> dict[str, Any]:
    return {
        "GeoVerdict (qwen3.6-35b-a3b)": summarize(
            read_csv(geoverdict_qwen),
            denominator=100,
        ),
        "GeoVerdict (doubao-seed-2.0-pro)": summarize(
            read_csv(geoverdict_doubao),
            denominator=100,
        ),
    }


def mapbench_direct_baselines(baselines_json: Path) -> dict[str, Any]:
    payload = json.loads(baselines_json.read_text(encoding="utf-8"))
    if payload["thresholds_km"] != list(THRESHOLDS_KM):
        raise ValueError("MAPBench direct-baseline thresholds do not match")
    return payload["methods"]


def build_payload(
    baselines: dict[str, Path],
    benchmark_manifest: Path,
    doubao_manifest: Path,
    ablations: dict[str, Path],
    slice_budgets: dict[str, Path],
    mapbench_geoverdict_qwen: Path,
    mapbench_geoverdict_doubao: Path,
    mapbench_baselines_json: Path,
) -> dict[str, Any]:
    benchmark = benchmark_metrics(benchmark_manifest, ablations)
    return {
        "schema_version": 1,
        "thresholds_km": list(THRESHOLDS_KM),
        "denominator_policy": (
            "Fixed dataset size; missing or invalid predictions count as misses."
        ),
        "main_table": {
            **baseline_metrics(baselines),
            "GeoVerdict (qwen3.6-35b-a3b)": benchmark[
                "GeoVerdict (qwen3.6-35b-a3b, K=5)"
            ],
            "GeoVerdict (doubao-seed-2.0-pro)": summarize(
                read_csv(doubao_manifest)
            ),
        },
        "ablation_table": benchmark,
        "slice_budget": slice_budget_metrics(slice_budgets),
        "mapbench_v2_n100_direct_baselines": mapbench_direct_baselines(
            mapbench_baselines_json
        ),
        "mapbench_v2_n100": mapbench_metrics(
            mapbench_geoverdict_qwen, mapbench_geoverdict_doubao
        ),
    }


def _parse_label_path(spec: str) -> tuple[str, Path]:
    parts = spec.split("=", 1)
    if len(parts) != 2:
        raise SystemExit(f"Invalid LABEL=PATH format: {spec!r}")
    return parts[0], _resolve(parts[1])


def _collect_repeatable(
    values: list[str], label: str
) -> dict[str, Path]:
    collected: dict[str, Path] = {}
    for spec in values:
        name, path = _parse_label_path(spec)
        collected[name] = path
    if not collected:
        while True:
            raw = input(f"{label} (LABEL=PATH, empty to stop): ").strip()
            if not raw:
                break
            name, path = _parse_label_path(raw)
            collected[name] = path
    if not collected:
        raise SystemExit(f"At least one {label} is required")
    return collected


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--baseline",
        action="append",
        default=[],
        metavar="LABEL=PATH",
        help="Baseline distance file as LABEL=PATH. Repeatable.",
    )
    parser.add_argument("--benchmark-manifest", help="GeoVerdict Qwen K=5 run_manifest.csv")
    parser.add_argument("--doubao-manifest", help="GeoVerdict Doubao run_manifest.csv")
    parser.add_argument(
        "--ablation",
        action="append",
        default=[],
        metavar="LABEL=PATH",
        help="Ablation run_manifest.csv as LABEL=PATH. Repeatable.",
    )
    parser.add_argument(
        "--slice-budget",
        action="append",
        default=[],
        metavar="LABEL=PATH",
        help="Slice-budget run_manifest.csv as LABEL=PATH. Repeatable.",
    )
    parser.add_argument("--mapbench-geoverdict-qwen", help="MAPBench GeoVerdict Qwen results.csv")
    parser.add_argument("--mapbench-geoverdict-doubao", help="MAPBench GeoVerdict Doubao results.csv")
    parser.add_argument("--mapbench-baselines-json", help="MAPBench direct baselines summary JSON path")
    parser.add_argument("--output", help="Output JSON path")
    parser.add_argument(
        "--write",
        action="store_true",
        help="write the canonical result to the output path",
    )
    args = parser.parse_args()

    baselines = _collect_repeatable(args.baseline, "baseline")
    benchmark_manifest = (
        _resolve(args.benchmark_manifest)
        if args.benchmark_manifest
        else _resolve(_prompt("GeoVerdict Qwen K=5 run_manifest.csv path"))
    )
    doubao_manifest = (
        _resolve(args.doubao_manifest)
        if args.doubao_manifest
        else _resolve(_prompt("GeoVerdict Doubao run_manifest.csv path"))
    )
    ablations = _collect_repeatable(args.ablation, "ablation")
    slice_budgets = _collect_repeatable(args.slice_budget, "slice-budget")
    mapbench_geoverdict_qwen = (
        _resolve(args.mapbench_geoverdict_qwen)
        if args.mapbench_geoverdict_qwen
        else _resolve(_prompt("MAPBench GeoVerdict Qwen results.csv path"))
    )
    mapbench_geoverdict_doubao = (
        _resolve(args.mapbench_geoverdict_doubao)
        if args.mapbench_geoverdict_doubao
        else _resolve(_prompt("MAPBench GeoVerdict Doubao results.csv path"))
    )
    mapbench_baselines_json = (
        _resolve(args.mapbench_baselines_json)
        if args.mapbench_baselines_json
        else _resolve(_prompt("MAPBench direct baselines summary JSON path"))
    )
    output_path = (
        _resolve(args.output) if args.output else _resolve(_prompt("Output JSON path"))
    )

    payload = build_payload(
        baselines,
        benchmark_manifest,
        doubao_manifest,
        ablations,
        slice_budgets,
        mapbench_geoverdict_qwen,
        mapbench_geoverdict_doubao,
        mapbench_baselines_json,
    )
    rendered = json.dumps(payload, ensure_ascii=False, indent=2)
    if args.write:
        output_path.parent.mkdir(parents=True, exist_ok=True)
        output_path.write_text(rendered + "\n", encoding="utf-8")
        print(output_path)
    else:
        print(rendered)


if __name__ == "__main__":
    main()
