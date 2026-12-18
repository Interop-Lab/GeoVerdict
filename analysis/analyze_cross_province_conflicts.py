"""Audit cross-province factual conflicts in the N=400 runs.

This script corresponds to the supplementary Dataset Documentation discussion
of conflicting-clue curation and audit evidence.
"""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path


ROOT = Path(__file__).resolve().parent.parent

PROVINCIAL_DIVISIONS = {
    "北京市", "天津市", "河北省", "山西省", "内蒙古自治区", "辽宁省",
    "吉林省", "黑龙江省", "上海市", "江苏省", "浙江省", "安徽省",
    "福建省", "江西省", "山东省", "河南省", "湖北省", "湖南省",
    "广东省", "广西壮族自治区", "海南省", "重庆市", "四川省", "贵州省",
    "云南省", "西藏自治区", "陕西省", "甘肃省", "青海省",
    "宁夏回族自治区", "新疆维吾尔自治区", "台湾省",
    "香港特别行政区", "澳门特别行政区",
}


def _resolve(p: str) -> Path:
    path = Path(p)
    return path if path.is_absolute() else ROOT / path


def _prompt(prompt: str) -> str:
    raw = input(f"{prompt}: ").strip()
    if not raw:
        raise SystemExit("Path cannot be empty")
    return raw


def benchmark_image_ids(manifest: Path) -> set[str]:
    with manifest.open(encoding="utf-8-sig", newline="") as handle:
        return {row["image_id"] for row in csv.DictReader(handle)}


def original_run_dirs(ids: set[str], runs_root: Path) -> dict[str, Path]:
    runs: dict[str, Path] = {}
    duplicates: set[str] = set()
    for run_dir in runs_root.iterdir():
        if not run_dir.is_dir():
            continue
        if not (run_dir / "result.json").exists() or not (run_dir / "evolution_log.json").exists():
            continue
        image_id = run_dir.name.rsplit("_run_", 1)[0]
        if image_id not in ids:
            continue
        if image_id in runs:
            duplicates.add(image_id)
        runs[image_id] = run_dir
    if duplicates:
        raise ValueError(f"Multiple original runs found for {len(duplicates)} images")
    if len(runs) != len(ids):
        raise ValueError(f"Expected {len(ids)} original runs, found {len(runs)}")
    return runs


def province_mentions(text: str) -> set[str]:
    return {province for province in PROVINCIAL_DIVISIONS if province in text}


def audit_run(image_id: str, run_dir: Path) -> dict[str, object]:
    evolution = json.loads((run_dir / "evolution_log.json").read_text(encoding="utf-8"))
    has_factual_issue = False
    conflicts: dict[tuple[str, str, tuple[str, ...]], dict[str, object]] = {}

    for round_record in evolution.get("rounds") or []:
        nodes = {node.get("id"): node for node in round_record.get("nodes") or []}
        for issue in round_record.get("open_issues") or []:
            if str(issue.get("issue_type") or "").upper() != "FACTUAL":
                continue
            has_factual_issue = True
            if not issue.get("support_obs_ids"):
                continue

            hypothesis = nodes.get(issue.get("hyp_id"), {})
            geo_path = (hypothesis.get("metadata") or {}).get("geo_path") or []
            if len(geo_path) < 2:
                continue
            hypothesis_province = None
            for token in geo_path:
                token = str(token).strip()
                if token in PROVINCIAL_DIVISIONS:
                    hypothesis_province = token
                    break
            if hypothesis_province is None:
                continue

            refute_id = issue.get("refute_obs_id") or issue.get("refute_id")
            refuting_observation = nodes.get(refute_id, {})
            metadata = refuting_observation.get("metadata") or {}
            semantics = str(metadata.get("semantics") or refuting_observation.get("description") or "")
            refuting_provinces = tuple(
                sorted(province_mentions(semantics) - {hypothesis_province})
            )
            if not refuting_provinces:
                continue

            issue_key = str(issue.get("key") or "")
            key = (issue_key, hypothesis_province, refuting_provinces)
            conflict = conflicts.setdefault(
                key,
                {
                    "issue_key": issue_key,
                    "hypothesis_province": hypothesis_province,
                    "refuting_provinces": list(refuting_provinces),
                    "support_observation_ids": list(issue.get("support_obs_ids") or []),
                    "refuting_observation_id": refute_id,
                    "refuting_observation_kind": metadata.get("kind"),
                    "refuting_observation_semantics": semantics,
                    "rounds": [],
                },
            )
            conflict["rounds"].append(round_record.get("round_number"))

    conflict_records = list(conflicts.values())
    return {
        "image_id": image_id,
        "has_factual_issue": has_factual_issue,
        "has_cross_province_factual_issue": bool(conflict_records),
        "unique_cross_province_issues": len(conflict_records),
        "conflicts": conflict_records,
        "run_dir": str(run_dir.relative_to(ROOT)),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", help="run_manifest.csv path")
    parser.add_argument("--runs-root", help="run directory root")
    parser.add_argument("--output-dir", help="output directory")
    args = parser.parse_args()

    manifest = _resolve(args.manifest) if args.manifest else _resolve(_prompt("run_manifest.csv path"))
    runs_root = _resolve(args.runs_root) if args.runs_root else _resolve(_prompt("run directory root"))
    output_dir = _resolve(args.output_dir) if args.output_dir else _resolve(_prompt("output directory"))

    ids = benchmark_image_ids(manifest)
    runs = original_run_dirs(ids, runs_root)
    records = [audit_run(image_id, runs[image_id]) for image_id in sorted(runs)]

    factual_count = sum(bool(record["has_factual_issue"]) for record in records)
    cross_count = sum(bool(record["has_cross_province_factual_issue"]) for record in records)
    summary = {
        "sample_size": len(records),
        "images_with_any_factual_issue": factual_count,
        "images_with_any_factual_issue_percent": 100 * factual_count / len(records),
        "images_with_cross_province_factual_issue": cross_count,
        "images_with_cross_province_factual_issue_percent": 100 * cross_count / len(records),
        "definition": (
            "A saved FACTUAL issue has at least one supporting observation and a "
            "refuting observation whose saved semantics explicitly names a different canonical "
            "Chinese provincial-level division from the supported hypothesis."
        ),
        "source": "Fixed K=5 GeoVerdict execution logs for the N=400 benchmark",
    }

    output_dir.mkdir(parents=True, exist_ok=True)
    summary_path = output_dir / "summary.json"
    audit_path = output_dir / "audit.csv"
    summary_path.write_text(json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    with audit_path.open("w", encoding="utf-8-sig", newline="") as handle:
        fieldnames = [
            "image_id",
            "has_factual_issue",
            "has_cross_province_factual_issue",
            "unique_cross_province_issues",
            "conflicts",
            "run_dir",
        ]
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        for record in records:
            row = dict(record)
            row["conflicts"] = json.dumps(row["conflicts"], ensure_ascii=False, separators=(",", ":"))
            writer.writerow(row)

    print(json.dumps(summary, ensure_ascii=False, indent=2))
    print(f"Wrote {summary_path}")
    print(f"Wrote {audit_path}")


if __name__ == "__main__":
    main()
