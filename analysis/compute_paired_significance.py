"""Compute paired significance tests for reported accuracy gains.

This script corresponds to the main paper's paired direct-comparison claims and
the supplementary Experimental Reproduction Details statistical-test table. The
fixed 400-image GeoVerdict-Bench denominator and fixed 100-image MAPBench
transfer denominator are preserved throughout. At each Acc@tau threshold, the
script reports an exact two-sided McNemar/binomial test, a paired bootstrap
confidence interval, Holm-adjusted p-values, and a sign test on raw geodesic
error.
"""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
from typing import Iterable

import numpy as np
from scipy.stats import binomtest


ROOT = Path(__file__).resolve().parent.parent
THRESHOLDS = (1, 25, 200, 750, 2500)
BOOTSTRAP_REPLICATES = 20_000
BOOTSTRAP_SEED = 20260728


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


def image_id(row: dict[str, str]) -> str:
    for key in ("image_id", "IMG_ID", "image_filename"):
        value = str(row.get(key) or "").strip()
        if value:
            return Path(value).stem
    raise ValueError(f"No image identifier column in row: {row}")


def distance_map(path: Path, distance_column: str = "distance_km") -> dict[str, float]:
    result: dict[str, float] = {}
    for row in read_csv(path):
        value = str(row.get(distance_column) or "").strip()
        if not value:
            continue
        result[image_id(row)] = float(value)
    return result


def paired_inputs(
    qwen_baseline: Path,
    qwen_manifest: Path,
    doubao_baseline: Path,
    doubao_manifest: Path,
) -> dict[str, tuple[dict[str, float], dict[str, float]]]:
    return {
        "qwen3.6-35b-a3b": (
            distance_map(qwen_baseline),
            distance_map(qwen_manifest),
        ),
        "doubao-seed-2.0-pro": (
            distance_map(doubao_baseline),
            distance_map(doubao_manifest),
        ),
    }


def mapbench_paired_inputs(
    direct_qwen: Path,
    geoverdict_qwen: Path,
    direct_doubao: Path,
    geoverdict_doubao: Path,
) -> dict[str, tuple[dict[str, float], dict[str, float]]]:
    return {
        "qwen3.6-35b-a3b": (
            distance_map(direct_qwen),
            distance_map(geoverdict_qwen),
        ),
        "doubao-seed-2.0-pro": (
            distance_map(direct_doubao),
            distance_map(geoverdict_doubao),
        ),
    }


def fixed_mapbench_ids(dataset: Path) -> list[str]:
    rows = read_csv(dataset)
    ids = sorted(image_id(row) for row in rows)
    if len(ids) != 100 or len(set(ids)) != 100:
        raise ValueError(f"Expected 100 unique MAPBench identifiers, found {len(set(ids))}")
    return ids


def paired_arrays(
    direct: dict[str, float], geoverdict: dict[str, float]
) -> tuple[list[str], np.ndarray, np.ndarray]:
    ids = sorted(set(direct) & set(geoverdict))
    if len(ids) != 400 or set(direct) != set(geoverdict):
        raise ValueError(
            "Paired main-result inputs must contain the same 400 image identifiers; "
            f"direct={len(direct)}, geoverdict={len(geoverdict)}, aligned={len(ids)}"
        )
    return (
        ids,
        np.asarray([direct[key] for key in ids], dtype=float),
        np.asarray([geoverdict[key] for key in ids], dtype=float),
    )


def paired_arrays_fixed(
    fixed_ids: list[str],
    direct: dict[str, float],
    geoverdict: dict[str, float],
) -> tuple[list[str], np.ndarray, np.ndarray]:
    fixed_set = set(fixed_ids)
    unexpected = (set(direct) | set(geoverdict)) - fixed_set
    if unexpected:
        raise ValueError(
            "Predictions contain identifiers outside the fixed sample: "
            f"{sorted(unexpected)[:10]}"
        )
    return (
        fixed_ids,
        np.asarray([direct.get(key, np.inf) for key in fixed_ids], dtype=float),
        np.asarray([geoverdict.get(key, np.inf) for key in fixed_ids], dtype=float),
    )


def bootstrap_difference_ci(
    direct_hit: np.ndarray,
    geoverdict_hit: np.ndarray,
    *,
    seed: int,
) -> tuple[float, float]:
    rng = np.random.default_rng(seed)
    paired_difference = geoverdict_hit.astype(float) - direct_hit.astype(float)
    samples = rng.choice(
        paired_difference,
        size=(BOOTSTRAP_REPLICATES, len(paired_difference)),
        replace=True,
    )
    distribution = samples.mean(axis=1) * 100.0
    lower, upper = np.quantile(distribution, [0.025, 0.975])
    return float(lower), float(upper)


def holm_adjust(p_values: Iterable[float]) -> list[float]:
    values = list(p_values)
    order = sorted(range(len(values)), key=values.__getitem__)
    adjusted = [1.0] * len(values)
    running = 0.0
    total = len(values)
    for rank, index in enumerate(order):
        candidate = min(1.0, (total - rank) * values[index])
        running = max(running, candidate)
        adjusted[index] = running
    return adjusted


def threshold_test(
    direct_distance: np.ndarray,
    geoverdict_distance: np.ndarray,
    threshold: int,
    *,
    seed: int,
) -> dict[str, float | int]:
    direct_hit = direct_distance <= threshold
    geoverdict_hit = geoverdict_distance <= threshold
    gain = int(np.sum(~direct_hit & geoverdict_hit))
    loss = int(np.sum(direct_hit & ~geoverdict_hit))
    both_hit = int(np.sum(direct_hit & geoverdict_hit))
    both_miss = int(np.sum(~direct_hit & ~geoverdict_hit))
    discordant = gain + loss
    p_value = (
        float(binomtest(gain, discordant, 0.5, alternative="two-sided").pvalue)
        if discordant
        else 1.0
    )
    ci_low, ci_high = bootstrap_difference_ci(
        direct_hit, geoverdict_hit, seed=seed
    )
    return {
        "threshold_km": threshold,
        "sample_size": int(len(direct_hit)),
        "both_correct": both_hit,
        "direct_only_correct": loss,
        "geoverdict_only_correct": gain,
        "both_incorrect": both_miss,
        "discordant_pairs": discordant,
        "direct_accuracy_percent": float(direct_hit.mean() * 100.0),
        "geoverdict_accuracy_percent": float(geoverdict_hit.mean() * 100.0),
        "paired_difference_points": float(
            (geoverdict_hit.mean() - direct_hit.mean()) * 100.0
        ),
        "paired_bootstrap_95ci_points": [ci_low, ci_high],
        "mcnemar_exact_p_value": p_value,
    }


def error_sign_test(
    direct_distance: np.ndarray, geoverdict_distance: np.ndarray
) -> dict[str, float | int]:
    improved = int(np.sum(geoverdict_distance < direct_distance))
    worsened = int(np.sum(geoverdict_distance > direct_distance))
    tied = int(np.sum(geoverdict_distance == direct_distance))
    non_tied = improved + worsened
    p_value = (
        float(binomtest(improved, non_tied, 0.5, alternative="two-sided").pvalue)
        if non_tied
        else 1.0
    )
    return {
        "sample_size": int(len(direct_distance)),
        "improved": improved,
        "worsened": worsened,
        "tied": tied,
        "improved_percent": float(improved / len(direct_distance) * 100.0),
        "two_sided_sign_test_p_value": p_value,
        "median_smoothed_direct_to_geoverdict_error_ratio": float(
            np.median((direct_distance + 1.0) / (geoverdict_distance + 1.0))
        ),
        "ratio_smoothing_km": 1.0,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--benchmark-manifest", help="GeoVerdict Qwen benchmark run_manifest.csv")
    parser.add_argument("--benchmark-baseline", help="Qwen direct-prompting baseline results.csv")
    parser.add_argument("--doubao-manifest", help="GeoVerdict Doubao run_manifest.csv")
    parser.add_argument("--doubao-baseline", help="Doubao direct-prompting baseline results.csv")
    parser.add_argument("--mapbench-dataset", help="MAPBench-V2-100.csv dataset path")
    parser.add_argument("--mapbench-direct-qwen", help="MAPBench direct Qwen results.csv")
    parser.add_argument("--mapbench-geoverdict-qwen", help="MAPBench GeoVerdict Qwen results.csv")
    parser.add_argument("--mapbench-direct-doubao", help="MAPBench direct Doubao results.csv")
    parser.add_argument("--mapbench-geoverdict-doubao", help="MAPBench GeoVerdict Doubao results.csv")
    parser.add_argument("--output", help="Output JSON path")
    args = parser.parse_args()

    benchmark_manifest = (
        _resolve(args.benchmark_manifest)
        if args.benchmark_manifest
        else _resolve(_prompt("GeoVerdict Qwen benchmark run_manifest.csv path"))
    )
    benchmark_baseline = (
        _resolve(args.benchmark_baseline)
        if args.benchmark_baseline
        else _resolve(_prompt("Qwen direct-prompting baseline results.csv path"))
    )
    doubao_manifest = (
        _resolve(args.doubao_manifest)
        if args.doubao_manifest
        else _resolve(_prompt("GeoVerdict Doubao run_manifest.csv path"))
    )
    doubao_baseline = (
        _resolve(args.doubao_baseline)
        if args.doubao_baseline
        else _resolve(_prompt("Doubao direct-prompting baseline results.csv path"))
    )
    mapbench_dataset = (
        _resolve(args.mapbench_dataset)
        if args.mapbench_dataset
        else _resolve(_prompt("MAPBench-V2-100.csv dataset path"))
    )
    mapbench_direct_qwen = (
        _resolve(args.mapbench_direct_qwen)
        if args.mapbench_direct_qwen
        else _resolve(_prompt("MAPBench direct Qwen results.csv path"))
    )
    mapbench_geoverdict_qwen = (
        _resolve(args.mapbench_geoverdict_qwen)
        if args.mapbench_geoverdict_qwen
        else _resolve(_prompt("MAPBench GeoVerdict Qwen results.csv path"))
    )
    mapbench_direct_doubao = (
        _resolve(args.mapbench_direct_doubao)
        if args.mapbench_direct_doubao
        else _resolve(_prompt("MAPBench direct Doubao results.csv path"))
    )
    mapbench_geoverdict_doubao = (
        _resolve(args.mapbench_geoverdict_doubao)
        if args.mapbench_geoverdict_doubao
        else _resolve(_prompt("MAPBench GeoVerdict Doubao results.csv path"))
    )
    output_path = (
        _resolve(args.output) if args.output else _resolve(_prompt("Output JSON path"))
    )

    paired = paired_inputs(
        benchmark_baseline,
        benchmark_manifest,
        doubao_baseline,
        doubao_manifest,
    )
    methods: dict[str, dict] = {}
    flat_tests: list[dict] = []
    for method_index, (backbone, pair) in enumerate(paired.items()):
        ids, direct, geoverdict = paired_arrays(*pair)
        tests = [
            threshold_test(
                direct,
                geoverdict,
                threshold,
                seed=BOOTSTRAP_SEED + method_index * 100 + threshold,
            )
            for threshold in THRESHOLDS
        ]
        for test in tests:
            test["_holm_key"] = f"{backbone}@{test['threshold_km']}km"
            flat_tests.append(test)
        methods[backbone] = {
            "sample_size": len(ids),
            "image_ids_sha256_input_order": "sorted image identifiers",
            "threshold_tests": tests,
            "raw_error_sign_test": error_sign_test(direct, geoverdict),
        }

    adjusted = holm_adjust(
        float(test["mcnemar_exact_p_value"]) for test in flat_tests
    )
    for test, adjusted_p in zip(flat_tests, adjusted):
        test["holm_adjusted_p_value_across_10_threshold_tests"] = adjusted_p
        del test["_holm_key"]

    mapbench_methods: dict[str, dict] = {}
    mapbench_flat_tests: list[dict] = []
    mapbench_ids = fixed_mapbench_ids(mapbench_dataset)
    mapbench_paired = mapbench_paired_inputs(
        mapbench_direct_qwen,
        mapbench_geoverdict_qwen,
        mapbench_direct_doubao,
        mapbench_geoverdict_doubao,
    )
    for method_index, (backbone, pair) in enumerate(mapbench_paired.items()):
        ids, direct, geoverdict = paired_arrays_fixed(mapbench_ids, *pair)
        tests = [
            threshold_test(
                direct,
                geoverdict,
                threshold,
                seed=BOOTSTRAP_SEED + 10_000 + method_index * 100 + threshold,
            )
            for threshold in THRESHOLDS
        ]
        for test in tests:
            test["_holm_key"] = f"{backbone}@{test['threshold_km']}km"
            mapbench_flat_tests.append(test)
        mapbench_methods[backbone] = {
            "sample_size": len(ids),
            "missing_direct_predictions": int(np.sum(~np.isfinite(direct))),
            "missing_geoverdict_predictions": int(
                np.sum(~np.isfinite(geoverdict))
            ),
            "missing_prediction_policy": "counted as a miss",
            "threshold_tests": tests,
            "raw_error_sign_test": error_sign_test(direct, geoverdict),
        }

    mapbench_adjusted = holm_adjust(
        float(test["mcnemar_exact_p_value"]) for test in mapbench_flat_tests
    )
    for test, adjusted_p in zip(mapbench_flat_tests, mapbench_adjusted):
        test["holm_adjusted_p_value_across_10_threshold_tests"] = adjusted_p
        del test["_holm_key"]

    output = {
        "schema_version": 1,
        "thresholds_km": list(THRESHOLDS),
        "fixed_denominator": 400,
        "bootstrap": {
            "replicates": BOOTSTRAP_REPLICATES,
            "base_seed": BOOTSTRAP_SEED,
            "interval": "paired percentile 95% CI",
        },
        "multiple_testing": {
            "method": "Holm family-wise error correction",
            "family": "2 backbones x 5 Acc@tau thresholds",
        },
        "methods": methods,
        "mapbench_transfer": {
            "fixed_denominator": 100,
            "sample": "MAPBench-V2-test fixed random-seed-0 subset",
            "multiple_testing": {
                "method": "Holm family-wise error correction",
                "family": "2 backbones x 5 Acc@tau thresholds",
            },
            "methods": mapbench_methods,
        },
    }
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(output, indent=2), encoding="utf-8")
    print(json.dumps(output, indent=2))


if __name__ == "__main__":
    main()
