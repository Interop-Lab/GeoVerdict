"""Recompute termination modes and mode-stratified accuracy.

This script corresponds to the supplementary Additional Results termination
mode table.

The saved runner logs distinguish a guard finalization caused by the exhausted
worker-dispatch budget from an ordinary finalization.  An ordinary finalization
with no saved open issue is a verdict; an ordinary finalization with residual
issues is evidence-limited.  Guard finalization is budget-limited even when the
last graph snapshot happens to contain no open issue.
"""

from __future__ import annotations

import argparse
import csv
import json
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


def classify(final_entry: dict[str, Any]) -> str:
    rationale = str(final_entry.get("rationale") or "").lower()
    chosen_by = str(final_entry.get("chosen_by") or "").lower()
    if chosen_by == "guard" and "budget" in rationale:
        return "budget_limited"
    if final_entry.get("open_issues"):
        return "evidence_limited"
    return "verdict"


def summarize_mode(distances: list[float], total_runs: int) -> dict[str, Any]:
    counts = {
        str(threshold): sum(distance <= threshold for distance in distances)
        for threshold in THRESHOLDS
    }
    denominator = len(distances)
    return {
        "runs": denominator,
        "share_percent": denominator / total_runs * 100.0,
        "hit_counts": counts,
        "accuracy_percent": {
            key: (value / denominator * 100.0 if denominator else None)
            for key, value in counts.items()
        },
    }


def load_distance_fallback(path: Path | None) -> dict[str, float]:
    if path is None:
        return {}
    rows = read_csv(path)
    distances = {row["IMG_ID"]: float(row["distance_km"]) for row in rows}
    if len(distances) != 400:
        raise ValueError(f"Expected 400 fallback distances in {path}, found {len(distances)}")
    return distances


def summarize_experiment(root: Path, distance_file: Path | None) -> dict[str, Any]:
    rows = read_csv(root / "run_manifest.csv")
    if len(rows) != 400:
        raise ValueError(f"Expected 400 runs under {root}, found {len(rows)}")
    fallback_distances = load_distance_fallback(distance_file)

    by_mode: dict[str, list[float]] = {
        "verdict": [],
        "evidence_limited": [],
        "budget_limited": [],
    }
    for row in rows:
        run_id = row["run_id"]
        log_path = root / run_id / "evolution_log.json"
        payload = json.loads(log_path.read_text(encoding="utf-8"))
        finalizers = [
            entry
            for entry in payload.get("rounds", [])
            if entry.get("agent_action") == "finalize"
        ]
        if len(finalizers) != 1:
            raise ValueError(f"Expected one finalize record in {log_path}")
        distance_text = row["distance_km"].strip()
        if distance_text:
            distance = float(distance_text)
        else:
            try:
                distance = fallback_distances[row["image_id"]]
            except KeyError as exc:
                raise ValueError(
                    f"Missing distance for {row['image_id']} in {root}"
                ) from exc
        by_mode[classify(finalizers[0])].append(distance)

    result = {
        mode: summarize_mode(distances, len(rows))
        for mode, distances in by_mode.items()
    }
    flagged = by_mode["evidence_limited"] + by_mode["budget_limited"]
    result["flagged_combined"] = summarize_mode(flagged, len(rows))
    return {
        "runs": len(rows),
        "classification_rule": (
            "guard finalization with a budget rationale is budget_limited; "
            "otherwise residual open issues imply evidence_limited; "
            "an ordinary finalization with no open issues is verdict"
        ),
        "modes": result,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--experiment", action="append", default=[],
        help="Experiment as LABEL=ROOT_PATH[:DISTANCE_FILE]. Repeatable.",
    )
    parser.add_argument("--output", help="Output JSON path")
    args = parser.parse_args()

    experiments: dict[str, dict[str, Any]] = {}
    for spec in args.experiment:
        parts = spec.split("=", 1)
        if len(parts) != 2:
            raise SystemExit(f"Invalid --experiment format: {spec!r} (use LABEL=ROOT_PATH[:DISTANCE_FILE])")
        label, rest = parts
        if ":" in rest:
            root_str, dist_str = rest.rsplit(":", 1)
            experiments[label] = {"root": _resolve(root_str), "distance_file": _resolve(dist_str)}
        else:
            experiments[label] = {"root": _resolve(rest), "distance_file": None}

    if not experiments:
        while True:
            raw = input("Experiment (LABEL=ROOT_PATH[:DISTANCE_FILE], empty to stop): ").strip()
            if not raw:
                break
            parts = raw.split("=", 1)
            if len(parts) != 2:
                print("Invalid format. Use LABEL=ROOT_PATH[:DISTANCE_FILE]")
                continue
            label, rest = parts
            if ":" in rest:
                root_str, dist_str = rest.rsplit(":", 1)
                experiments[label] = {"root": _resolve(root_str), "distance_file": _resolve(dist_str)}
            else:
                experiments[label] = {"root": _resolve(rest), "distance_file": None}

    if not experiments:
        raise SystemExit("At least one experiment is required")

    output_path = _resolve(args.output) if args.output else _resolve(_prompt("Output JSON path"))

    output = {
        "schema_version": 1,
        "thresholds_km": list(THRESHOLDS),
        "experiments": {
            label: summarize_experiment(
                config["root"],
                config["distance_file"],
            )
            for label, config in experiments.items()
        },
    }
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(output, indent=2), encoding="utf-8")
    print(json.dumps(output, indent=2))


if __name__ == "__main__":
    main()
