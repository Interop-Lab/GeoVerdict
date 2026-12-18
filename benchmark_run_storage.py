"""Canonical storage layout for benchmark run artifacts.

New runs are grouped under stable experiment directories::

    results/benchmark_runs/main_experiment/<run_id>
    results/benchmark_runs/ablation4/<run_id>
    results/benchmark_runs/ablation1/<run_id>
    results/benchmark_runs/ablation2/<run_id>
    results/benchmark_runs/ablation3/<run_id>
    results/benchmark_runs/without_audit/<run_id>
    results/benchmark_runs/random_legal_supervisor/<run_id>

Readers also accept run directories stored directly under
``results/benchmark_runs``.  This keeps flat-layout results and checkpoints usable
without silently moving user data at startup.
"""

from __future__ import annotations

import pathlib
from typing import Iterable, Optional


DEFAULT_RUNS_ROOT = pathlib.Path("results") / "benchmark_runs"
RUN_BUCKETS = (
    "main_experiment",
    "ablation1",
    "ablation2",
    "ablation3",
    "ablation4",
    "without_audit",
    "random_legal_supervisor",
)


def storage_bucket_for_variant(experiment_variant: str) -> str:
    """Map every supported experiment variant into a stable storage bucket.

    Interaction experiments retain their precise variant in the run ID and
    metadata.  The external-tools ablation has its own bucket because it is
    orthogonal to the four ablation modes.
    """

    variant = str(experiment_variant or "full").strip().lower()
    if variant in {"full"}:
        return "main_experiment"
    if variant in {"without_external_tools", "ablation4"}:
        return "ablation4"
    if variant in {"ablation1"}:
        return "ablation1"
    if variant in {"ablation2", "ablation1_ablation2"}:
        return "ablation2"
    if variant in {"ablation3", "ablation1_ablation3"}:
        return "ablation3"
    if variant == "without_audit":
        return "without_audit"
    if variant == "random_legal_supervisor":
        return "random_legal_supervisor"
    raise ValueError(f"Unsupported experiment variant: {experiment_variant!r}")


def ensure_run_buckets(
    runs_root: pathlib.Path = DEFAULT_RUNS_ROOT,
) -> pathlib.Path:
    """Create the canonical root and its experiment directories."""

    root = pathlib.Path(runs_root)
    root.mkdir(parents=True, exist_ok=True)
    for bucket in RUN_BUCKETS:
        (root / bucket).mkdir(parents=True, exist_ok=True)
    return root


def iter_run_dirs(
    runs_root: pathlib.Path = DEFAULT_RUNS_ROOT,
) -> Iterable[pathlib.Path]:
    """Yield bucketed and flat run directories, de-duplicated by run ID."""

    root = pathlib.Path(runs_root)
    if not root.exists():
        return

    seen: set[str] = set()
    for bucket in RUN_BUCKETS:
        bucket_dir = root / bucket
        if not bucket_dir.is_dir():
            continue
        for path in sorted(bucket_dir.iterdir()):
            if path.is_dir() and "_run_" in path.name and path.name not in seen:
                seen.add(path.name)
                yield path

    # Also inspect the supported flat layout.
    for path in sorted(root.iterdir()):
        if path.is_dir() and "_run_" in path.name and path.name not in seen:
            seen.add(path.name)
            yield path


def matching_run_dirs(
    image_id: str,
    runs_root: pathlib.Path = DEFAULT_RUNS_ROOT,
) -> list[pathlib.Path]:
    prefix = f"{image_id}_run_"
    return [path for path in iter_run_dirs(runs_root) if path.name.startswith(prefix)]


def find_run_dir(
    run_id: str,
    runs_root: pathlib.Path = DEFAULT_RUNS_ROOT,
    experiment_variant: Optional[str] = None,
) -> Optional[pathlib.Path]:
    """Resolve a run ID across the bucketed layout and supported flat layout."""

    root = pathlib.Path(runs_root)
    if experiment_variant is not None:
        preferred = root / storage_bucket_for_variant(experiment_variant) / run_id
        if preferred.is_dir():
            return preferred

    for bucket in RUN_BUCKETS:
        candidate = root / bucket / run_id
        if candidate.is_dir():
            return candidate

    legacy = root / run_id
    if legacy.is_dir():
        return legacy
    return None


def run_dir_for_variant(
    run_id: str,
    experiment_variant: str,
    runs_root: pathlib.Path = DEFAULT_RUNS_ROOT,
) -> pathlib.Path:
    """Return an existing run path or the canonical path for a new run."""

    existing = find_run_dir(run_id, runs_root, experiment_variant)
    if existing is not None:
        return existing
    root = ensure_run_buckets(runs_root)
    return root / storage_bucket_for_variant(experiment_variant) / run_id
