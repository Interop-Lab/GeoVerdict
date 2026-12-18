"""Audit retained inference-time query records for benchmark-domain leakage.

The GeoVerdict runs retain two different kinds of query evidence:

* ``grounded_facts`` are structured results of executed map/POI grounding.
* ``grounding_hints`` preserve web/map query text proposed or reported by an
  agent, but do not by themselves prove that the provider call was executed.

This script corresponds to the supplementary Dataset Documentation leakage
audit and the reproducibility evidence map.
"""

from __future__ import annotations

import argparse
import csv
import json
import re
from collections import Counter
from pathlib import Path
from typing import Any, Iterable, Iterator
from urllib.parse import urlsplit


ROOT = Path(__file__).resolve().parent.parent
URL_RE = re.compile(r"https?://[^\s<>'\"\\]+", re.IGNORECASE)
WEB_TOOL_MARKERS = ("baidu", "tavily", "web", "image_search", "search")
MAP_TOOL_MARKERS = ("amap", "map", "geocode", "nearby", "poi")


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


def walk_scalars(value: Any, path: str = "$") -> Iterator[tuple[str, Any]]:
    if isinstance(value, dict):
        for key, child in value.items():
            yield from walk_scalars(child, f"{path}.{key}")
    elif isinstance(value, list):
        for index, child in enumerate(value):
            yield from walk_scalars(child, f"{path}[{index}]")
    elif isinstance(value, (str, int, float, bool)) or value is None:
        yield path, value


def normalized_domain(value: str) -> str:
    text = value.strip().lower().rstrip(".")
    if "://" in text:
        text = urlsplit(text).hostname or ""
    return text.removeprefix("www.").rstrip(".")


def domain_matches(host: str, forbidden_domains: tuple[str, ...]) -> bool:
    normalized_host = normalized_domain(host)
    return any(
        normalized_host == domain or normalized_host.endswith(f".{domain}")
        for domain in forbidden_domains
    )


def text_matches(text: str, forbidden_domains: tuple[str, ...]) -> list[str]:
    lowered = text.lower()
    return [domain for domain in forbidden_domains if domain in lowered]


def tool_family(tool: str) -> str:
    lowered = tool.lower()
    if any(marker in lowered for marker in MAP_TOOL_MARKERS):
        return "map"
    if any(marker in lowered for marker in WEB_TOOL_MARKERS):
        return "web"
    return "other"


def parsed_slice_analyses(results: dict[str, Any]) -> Iterable[dict[str, Any]]:
    for analysis in results.get("slice_analyses") or []:
        if not isinstance(analysis, dict):
            continue
        parsed = analysis.get("parsed")
        if isinstance(parsed, dict):
            yield parsed


def collect_query_records(
    *,
    backbone: str,
    image_id: str,
    run_id: str,
    results: dict[str, Any],
    forbidden_domains: tuple[str, ...],
) -> list[dict[str, Any]]:
    records: list[dict[str, Any]] = []
    seen: set[tuple[str, str, str, str]] = set()

    def add_record(
        record_type: str,
        tool: Any,
        query: Any,
        context: dict[str, Any],
    ) -> None:
        tool_text = str(tool or "").strip()
        query_text = str(query or "").strip()
        context_text = " | ".join(
            str(context.get(key) or "").strip()
            for key in ("resolved_name", "address", "reason", "observation", "reasoning")
            if context.get(key) not in (None, "")
        )
        key = (record_type, tool_text, query_text, context_text)
        if not query_text or key in seen:
            return
        seen.add(key)
        combined = " | ".join(part for part in (query_text, context_text) if part)
        matches = text_matches(combined, forbidden_domains)
        url_hosts = sorted(
            {
                normalized_domain(match)
                for match in URL_RE.findall(combined)
                if normalized_domain(match)
            }
        )
        records.append(
            {
                "backbone": backbone,
                "image_id": image_id,
                "run_id": run_id,
                "record_type": record_type,
                "execution_status": (
                    "executed" if record_type == "executed_grounding" else "not_proven"
                ),
                "tool": tool_text,
                "tool_family": tool_family(tool_text),
                "query_text": query_text,
                "context": context_text,
                "url_hosts": ";".join(url_hosts),
                "forbidden_matches": ";".join(matches),
            }
        )

    for fact in results.get("grounded_facts") or []:
        if isinstance(fact, dict):
            add_record(
                "executed_grounding",
                fact.get("source_tool"),
                fact.get("query_text"),
                fact,
            )

    for parsed in parsed_slice_analyses(results):
        for hint in parsed.get("grounding_hints") or []:
            if isinstance(hint, dict):
                add_record(
                    "recorded_grounding_hint",
                    hint.get("tool"),
                    hint.get("query_text"),
                    hint,
                )

    return records


def collect_raw_hits(
    *,
    backbone: str,
    image_id: str,
    run_id: str,
    source_name: str,
    payload: Any,
    forbidden_domains: tuple[str, ...],
) -> tuple[list[dict[str, str]], set[str]]:
    hits: list[dict[str, str]] = []
    url_hosts: set[str] = set()
    seen_hits: set[tuple[str, str, str]] = set()
    for json_path, scalar in walk_scalars(payload):
        if not isinstance(scalar, str) or not scalar:
            continue
        matches = text_matches(scalar, forbidden_domains)
        for url in URL_RE.findall(scalar):
            host = normalized_domain(url)
            if host:
                url_hosts.add(host)
            if domain_matches(host, forbidden_domains):
                matches.extend(
                    domain for domain in forbidden_domains if domain_matches(host, (domain,))
                )
        for domain in sorted(set(matches)):
            excerpt = " ".join(scalar.split())
            if len(excerpt) > 500:
                excerpt = excerpt[:497] + "..."
            key = (json_path, domain, excerpt)
            if key in seen_hits:
                continue
            seen_hits.add(key)
            hits.append(
                {
                    "backbone": backbone,
                    "image_id": image_id,
                    "run_id": run_id,
                    "source_file": source_name,
                    "json_path": json_path,
                    "forbidden_domain": domain,
                    "excerpt": excerpt,
                }
            )
    return hits, url_hosts


def audit_experiment(
    backbone: str,
    root: Path,
    forbidden_domains: tuple[str, ...],
) -> dict[str, Any]:
    rows = read_csv(root / "run_manifest.csv")
    if len(rows) != 400:
        raise ValueError(f"Expected 400 runs under {root}, found {len(rows)}")

    query_records: list[dict[str, Any]] = []
    raw_hits: list[dict[str, str]] = []
    url_hosts: set[str] = set()
    missing_files: list[str] = []

    for index, row in enumerate(rows, start=1):
        image_id = row["image_id"]
        run_id = row["run_id"]
        run_root = root / run_id
        result_path = run_root / "result.json"
        evolution_path = run_root / "evolution_log.json"
        if not result_path.is_file() or not evolution_path.is_file():
            missing_files.append(run_id)
            continue

        result_payload = json.loads(result_path.read_text(encoding="utf-8"))
        results = result_payload.get("results") or {}
        query_records.extend(
            collect_query_records(
                backbone=backbone,
                image_id=image_id,
                run_id=run_id,
                results=results,
                forbidden_domains=forbidden_domains,
            )
        )

        for path, payload in (
            (result_path, result_payload),
            (
                evolution_path,
                json.loads(evolution_path.read_text(encoding="utf-8")),
            ),
        ):
            hits, hosts = collect_raw_hits(
                backbone=backbone,
                image_id=image_id,
                run_id=run_id,
                source_name=path.name,
                payload=payload,
                forbidden_domains=forbidden_domains,
            )
            raw_hits.extend(hits)
            url_hosts.update(hosts)
        if index % 100 == 0:
            print(
                f"[{backbone}] scanned {index}/{len(rows)} runs",
                flush=True,
            )

    record_counts = Counter(record["record_type"] for record in query_records)
    family_counts = Counter(record["tool_family"] for record in query_records)
    executed_web_records = [
        record
        for record in query_records
        if record["execution_status"] == "executed" and record["tool_family"] == "web"
    ]
    hinted_web_records = [
        record
        for record in query_records
        if record["record_type"] == "recorded_grounding_hint"
        and record["tool_family"] == "web"
    ]
    query_hits = [record for record in query_records if record["forbidden_matches"]]
    return {
        "backbone": backbone,
        "runs_expected": 400,
        "runs_scanned": len(rows) - len(missing_files),
        "missing_run_files": missing_files,
        "query_records": query_records,
        "raw_hits": raw_hits,
        "url_hosts": sorted(url_hosts),
        "summary": {
            "structured_query_records": len(query_records),
            "record_type_counts": dict(sorted(record_counts.items())),
            "tool_family_counts": dict(sorted(family_counts.items())),
            "executed_web_query_records": len(executed_web_records),
            "recorded_web_query_hints": len(hinted_web_records),
            "unique_url_hosts_retained": len(url_hosts),
            "structured_query_hits": len(query_hits),
            "raw_record_hits": len(raw_hits),
        },
    }


def write_csv(path: Path, rows: list[dict[str, Any]], fieldnames: list[str]) -> None:
    with path.open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--experiment",
        action="append",
        default=[],
        metavar="LABEL=ROOT_PATH",
        help="Experiment as LABEL=ROOT_PATH. Repeatable.",
    )
    parser.add_argument(
        "--output-dir",
        help="Directory for JSON and CSV audit outputs.",
    )
    parser.add_argument(
        "--forbidden-domain",
        action="append",
        default=["tuxun.fun", "b68v.daai.fun"],
        help="Domain to flag. Repeat for additional domains.",
    )
    return parser.parse_args()


def _parse_experiment(spec: str) -> tuple[str, Path]:
    parts = spec.split("=", 1)
    if len(parts) != 2:
        raise SystemExit(f"Invalid --experiment format: {spec!r} (use LABEL=ROOT_PATH)")
    return parts[0], _resolve(parts[1])


def main() -> None:
    args = parse_args()
    forbidden_domains = tuple(
        sorted({normalized_domain(domain) for domain in args.forbidden_domain if domain})
    )
    if not forbidden_domains:
        raise ValueError("At least one forbidden domain is required")

    experiments: dict[str, Path] = {}
    for spec in args.experiment:
        label, root = _parse_experiment(spec)
        experiments[label] = root

    if not experiments:
        while True:
            raw = input("Experiment (LABEL=ROOT_PATH, empty to stop): ").strip()
            if not raw:
                break
            label, root = _parse_experiment(raw)
            experiments[label] = root

    if not experiments:
        raise SystemExit("At least one experiment is required")

    output_dir = (
        _resolve(args.output_dir) if args.output_dir else _resolve(_prompt("output directory"))
    )

    experiment_results = []
    for backbone, root in experiments.items():
        print(f"[{backbone}] auditing {root}", flush=True)
        experiment_results.append(
            audit_experiment(backbone, root, forbidden_domains)
        )
    all_queries = [
        record
        for experiment in experiment_results
        for record in experiment.pop("query_records")
    ]
    all_hits = [
        hit
        for experiment in experiment_results
        for hit in experiment.pop("raw_hits")
    ]
    structured_hits = [
        record for record in all_queries if record["forbidden_matches"]
    ]
    retained_url_hosts = sorted(
        {
            host
            for experiment in experiment_results
            for host in experiment.pop("url_hosts")
        }
    )
    recorded_web_hints = sum(
        experiment["summary"]["recorded_web_query_hints"]
        for experiment in experiment_results
    )
    executed_web_records = sum(
        experiment["summary"]["executed_web_query_records"]
        for experiment in experiment_results
    )

    provider_result_coverage_complete = not (
        recorded_web_hints > 0 and executed_web_records == 0
    )
    report = {
        "schema_version": 1,
        "forbidden_domains": list(forbidden_domains),
        "scope": {
            "backbones": list(experiments),
            "runs_expected": 800,
            "files_per_run": ["result.json", "evolution_log.json"],
            "structured_sources": [
                "results.grounded_facts (executed map/POI grounding)",
                "results.slice_analyses[].parsed.grounding_hints "
                "(recorded query hint; execution not proven)",
            ],
        },
        "experiments": experiment_results,
        "aggregate": {
            "runs_scanned": sum(item["runs_scanned"] for item in experiment_results),
            "structured_query_records": len(all_queries),
            "recorded_web_query_hints": recorded_web_hints,
            "executed_web_query_records": executed_web_records,
            "retained_unique_url_hosts": len(retained_url_hosts),
            "structured_query_hits": len(structured_hits),
            "raw_record_hits": len(all_hits),
            "images_with_any_hit": len(
                {
                    (hit["backbone"], hit["image_id"])
                    for hit in all_hits
                }
                | {
                    (hit["backbone"], hit["image_id"])
                    for hit in structured_hits
                }
            ),
        },
        "coverage_assessment": {
            "map_query_execution_records_available": True,
            "provider_result_url_coverage_complete": provider_result_coverage_complete,
            "record_level_zero_hit_supported": not structured_hits and not all_hits,
            "provider_level_zero_hit_supported": (
                provider_result_coverage_complete
                and not structured_hits
                and not all_hits
            ),
            "limitation": (
                "A zero retained-record hit means that no forbidden-domain string "
                "appears in the run artifacts. It is not proof that an "
                "unretained provider result page never contained that domain. "
                "grounding_hints are audited but are not counted as executed calls."
            ),
        },
        "retained_url_hosts": retained_url_hosts,
        "hits": all_hits,
        "structured_query_hits": structured_hits,
    }

    output_dir.mkdir(parents=True, exist_ok=True)
    (output_dir / "query_leakage_audit.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    write_csv(
        output_dir / "query_records.csv",
        all_queries,
        [
            "backbone",
            "image_id",
            "run_id",
            "record_type",
            "execution_status",
            "tool",
            "tool_family",
            "query_text",
            "context",
            "url_hosts",
            "forbidden_matches",
        ],
    )
    write_csv(
        output_dir / "hits.csv",
        all_hits,
        [
            "backbone",
            "image_id",
            "run_id",
            "source_file",
            "json_path",
            "forbidden_domain",
            "excerpt",
        ],
    )
    print(json.dumps(report["aggregate"], ensure_ascii=False, indent=2))
    print(json.dumps(report["coverage_assessment"], ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
