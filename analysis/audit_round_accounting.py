"""Audit the relationship between the round budget and recorded agent actions.

This script corresponds to the supplementary Additional Results
reasoning-process accounting notes.

The runner advances ``round_number`` after a normal worker dispatch.  One or
more ``commit_decision`` records may share that number, and final validation is
recorded separately after the last worker round.  This script reports all three
quantities and verifies that no run exceeds the configured ten worker-dispatch
rounds.
"""

from __future__ import annotations

import argparse
from collections import Counter
import json
from pathlib import Path
from statistics import mean
from typing import Any


ROOT = Path(__file__).resolve().parent.parent
MAX_WORKER_ROUNDS = 10


def _resolve(p: str) -> Path:
    path = Path(p)
    return path if path.is_absolute() else ROOT / path


def _prompt(prompt: str) -> str:
    raw = input(f"{prompt}: ").strip()
    if not raw:
        raise SystemExit("Path cannot be empty")
    return raw


def load_rounds(path: Path) -> list[dict[str, Any]]:
    payload = json.loads(path.read_text(encoding="utf-8"))
    rounds = payload.get("rounds")
    if not isinstance(rounds, list):
        raise ValueError(f"Missing round list: {path}")
    return [entry for entry in rounds if isinstance(entry, dict)]


def summarize_experiment(path: Path) -> dict[str, Any]:
    logs = sorted(path.glob("*/evolution_log.json"))
    if len(logs) != 400:
        raise ValueError(f"Expected 400 evolution logs under {path}, found {len(logs)}")

    distinct_rounds: list[int] = []
    action_counts: list[int] = []
    worker_dispatches: list[int] = []
    same_round_extras: list[int] = []
    commit_decisions: list[int] = []
    audit_key_commits: list[int] = []
    finalize_rounds: Counter[int] = Counter()
    finalized_runs = 0

    for log in logs:
        rounds = load_rounds(log)
        round_numbers = [int(entry["round_number"]) for entry in rounds]
        distinct = len(set(round_numbers))
        workers = [
            entry
            for entry in rounds
            if entry.get("agent_action") not in {"commit_decision", "finalize"}
        ]
        finalizers = [
            entry for entry in rounds if entry.get("agent_action") == "finalize"
        ]
        commits = [
            entry
            for entry in rounds
            if entry.get("agent_action") == "commit_decision"
        ]
        audit_commits = [
            entry
            for entry in commits
            if str(
                (entry.get("decision_context") or {}).get("primary_issue_key") or ""
            ).startswith("audit:")
        ]

        if len(workers) > MAX_WORKER_ROUNDS:
            raise AssertionError(
                f"{log} has {len(workers)} worker dispatches, exceeding "
                f"T_max={MAX_WORKER_ROUNDS}"
            )
        if len(finalizers) != 1:
            raise AssertionError(f"{log} has {len(finalizers)} finalize records")

        distinct_rounds.append(distinct)
        action_counts.append(len(rounds))
        worker_dispatches.append(len(workers))
        same_round_extras.append(len(rounds) - distinct)
        commit_decisions.append(len(commits))
        audit_key_commits.append(len(audit_commits))
        finalized_runs += 1
        finalize_rounds[int(finalizers[0]["round_number"])] += 1

    return {
        "runs": len(logs),
        "configured_max_worker_dispatch_rounds": MAX_WORKER_ROUNDS,
        "all_runs_with_exactly_one_finalize": finalized_runs == len(logs),
        "maximum_worker_dispatch_rounds_observed": max(worker_dispatches),
        "mean_worker_dispatch_rounds": mean(worker_dispatches),
        "mean_distinct_recorded_rounds": mean(distinct_rounds),
        "mean_recorded_agent_actions": mean(action_counts),
        "mean_same_round_extra_actions": mean(same_round_extras),
        "mean_commit_decisions": mean(commit_decisions),
        "commit_decision_count": sum(commit_decisions),
        "mean_commits_with_audit_primary_key": mean(audit_key_commits),
        "commits_with_audit_primary_key": sum(audit_key_commits),
        "finalize_round_distribution": {
            str(key): value for key, value in sorted(finalize_rounds.items())
        },
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--experiment", action="append", default=[],
        help="Experiment as LABEL=ROOT_PATH. Repeatable.",
    )
    parser.add_argument("--output", help="Output JSON path")
    args = parser.parse_args()

    experiments: dict[str, Path] = {}
    for spec in args.experiment:
        parts = spec.split("=", 1)
        if len(parts) != 2:
            raise SystemExit(f"Invalid --experiment format: {spec!r} (use LABEL=ROOT_PATH)")
        experiments[parts[0]] = _resolve(parts[1])

    if not experiments:
        while True:
            raw = input("Experiment (LABEL=ROOT_PATH, empty to stop): ").strip()
            if not raw:
                break
            parts = raw.split("=", 1)
            if len(parts) != 2:
                print("Invalid format. Use LABEL=ROOT_PATH")
                continue
            experiments[parts[0]] = _resolve(parts[1])

    if not experiments:
        raise SystemExit("At least one experiment is required")

    output_path = _resolve(args.output) if args.output else _resolve(_prompt("Output JSON path"))

    output = {
        "schema_version": 1,
        "round_definition": (
            "A recorded round is a distinct round_number in evolution_log.json."
        ),
        "worker_budget_definition": (
            "T_max=10 caps non-final, non-commit worker dispatches. "
            "Same-round commit_decision records do not consume another round. "
            "final validation may be recorded as round 11."
        ),
        "experiments": {
            label: summarize_experiment(path)
            for label, path in experiments.items()
        },
    }
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(output, indent=2), encoding="utf-8")
    print(json.dumps(output, indent=2))


if __name__ == "__main__":
    main()
