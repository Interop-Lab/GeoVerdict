"""Generate the three-panel GeoVerdict-Bench accuracy curves.

This script corresponds to the supplementary Additional Results accuracy-curve
figure. The x axis is piecewise logarithmic with equally wide intervals between
the five evaluation anchors: 1, 25, 200, 750, and 2500 km.
"""

from __future__ import annotations

import argparse
import csv
import math
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from scipy.interpolate import PchipInterpolator


ROOT = Path(__file__).resolve().parent.parent
ANCHORS = (1.0, 25.0, 200.0, 750.0, 2500.0)
SAMPLES_PER_INTERVAL = 20
DENOMINATOR = 400
TARGET_COLOR = "#C29A43"

CATEGORIES = (
    (
        "Open-source VLMs",
        (
            "Gemma-4-26B",
            "Gemma-4-31B",
            "Qwen3.6-35B",
            "Qwen3.6-27B",
            "Qwen3.5-122B",
            "MiniMax-M3",
            "Qwen3.5-397B",
            "GeoVerdict-Qwen",
        ),
    ),
    (
        "Visual Geo-localization",
        (
            "GeoCLIP",
            "Geo-R",
            "GeoReasoner",
            "SpotAgent",
            "GLOBE",
            "GeoSearch",
            "GeoVista",
            "GeoVerdict-Qwen",
        ),
    ),
    (
        "Proprietary VLMs",
        (
            "Qwen3.6-Plus",
            "GPT-5.4",
            "Gemini-3.1-Pro",
            "Doubao-Seed-2.0",
            "GeoVerdict-Doubao",
        ),
    ),
)


def _resolve(p: str) -> Path:
    path = Path(p)
    return path if path.is_absolute() else ROOT / path


def _prompt(prompt: str) -> str:
    raw = input(f"{prompt}: ").strip()
    if not raw:
        raise SystemExit("Path cannot be empty")
    return raw


def read_distances(path: Path) -> np.ndarray:
    with path.open("r", encoding="utf-8-sig", newline="") as handle:
        rows = list(csv.DictReader(handle))
    if len(rows) != DENOMINATOR:
        raise ValueError(f"{path}: expected {DENOMINATOR} rows, found {len(rows)}")
    distances = []
    for row in rows:
        try:
            value = float(row.get("distance_km") or "")
        except (TypeError, ValueError):
            value = math.inf
        distances.append(value if math.isfinite(value) and value >= 0 else math.inf)
    return np.asarray(distances, dtype=float)


def dense_thresholds() -> tuple[np.ndarray, np.ndarray]:
    thresholds: list[float] = []
    positions: list[float] = []
    for interval, (left, right) in enumerate(zip(ANCHORS, ANCHORS[1:])):
        values = np.geomspace(left, right, SAMPLES_PER_INTERVAL)
        if interval:
            values = values[1:]
        for value in values:
            local = math.log(float(value) / left) / math.log(right / left)
            thresholds.append(float(value))
            positions.append((interval + local) / (len(ANCHORS) - 1))
    return np.asarray(thresholds), np.asarray(positions)


def render(
    method_paths: dict[str, Path],
    figure_path: Path,
    points_path: Path,
) -> None:
    distances = {name: read_distances(path) for name, path in method_paths.items()}
    thresholds, positions = dense_thresholds()
    colors = (
        "#4C78A8",
        "#F58518",
        "#54A24B",
        "#B279A2",
        "#72B7B2",
        "#EECA3B",
        "#FF9DA6",
    )
    markers = ("o", "s", "^", "D", "v", "P", "X")
    plt.rcParams.update(
        {
            "font.family": "Times New Roman",
            "font.size": 11,
            "axes.titlesize": 13,
            "axes.labelsize": 11,
            "legend.fontsize": 8.5,
            "xtick.labelsize": 9.5,
            "ytick.labelsize": 9.5,
        }
    )
    fig, axes = plt.subplots(3, 1, figsize=(7.0, 11.6), constrained_layout=True)
    point_rows: list[dict[str, object]] = []
    smooth_x = np.linspace(0.0, 1.0, 801)

    for ax, (title, method_names) in zip(axes, CATEGORIES):
        for index, name in enumerate(method_names):
            values = distances[name]
            accuracy = np.asarray(
                [
                    100 * np.count_nonzero(values <= threshold) / DENOMINATOR
                    for threshold in thresholds
                ]
            )
            for x_value, threshold, score in zip(positions, thresholds, accuracy):
                point_rows.append(
                    {
                        "category": title,
                        "method": name,
                        "x_piecewise_log": f"{x_value:.8f}",
                        "threshold_km": f"{threshold:.8f}",
                        "accuracy_percent": f"{score:.6f}",
                    }
                )
            target = name.startswith("GeoVerdict-")
            smoothed = np.clip(
                PchipInterpolator(positions, accuracy)(smooth_x), 0.0, 100.0
            )
            ax.plot(
                smooth_x,
                smoothed,
                label=name,
                color=TARGET_COLOR if target else colors[index % len(colors)],
                linewidth=2.8 if target else 1.55,
                marker="*" if target else markers[index % len(markers)],
                markersize=7.5 if target else 4.0,
                markeredgecolor="white" if target else None,
                markeredgewidth=0.6 if target else 0.0,
                markevery=[0, 200, 400, 600, 800],
                zorder=10 if target else 3,
                alpha=1.0 if target else 0.9,
            )

        ax.set_xlim(0.0, 1.0)
        ax.set_ylim(0.0, 103.0)
        ax.set_xticks(
            np.linspace(0.0, 1.0, len(ANCHORS)),
            [str(int(value)) for value in ANCHORS],
        )
        ax.set_yticks(range(0, 101, 20))
        ax.set_xlabel("Distance (km; piecewise-log scale)")
        ax.set_ylabel("Accuracy (%)")
        ax.set_title(title, pad=7)
        ax.grid(axis="y", color="#BDBDBD", linestyle="--", linewidth=0.7, alpha=0.65)
        for position in (0.25, 0.5, 0.75):
            ax.axvline(position, color="#A8A8A8", linestyle=":", linewidth=0.9)
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
        ax.legend(
            loc="center right",
            frameon=True,
            fancybox=False,
            edgecolor="#AAAAAA",
            framealpha=0.96,
            borderpad=0.25,
            labelspacing=0.18,
            handlelength=1.25,
            handletextpad=0.4,
        )

    figure_path.parent.mkdir(parents=True, exist_ok=True)
    points_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(figure_path, dpi=400, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    with points_path.open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(point_rows[0]))
        writer.writeheader()
        writer.writerows(point_rows)
    print(figure_path)
    print(points_path)


def _parse_method(spec: str) -> tuple[str, Path]:
    parts = spec.split("=", 1)
    if len(parts) != 2:
        raise SystemExit(f"Invalid --method format: {spec!r} (use LABEL=PATH)")
    return parts[0], _resolve(parts[1])


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--method",
        action="append",
        default=[],
        metavar="LABEL=PATH",
        help="Method distance file as LABEL=PATH. Repeatable.",
    )
    parser.add_argument("--figure", help="Output figure path (PNG)")
    parser.add_argument("--points", help="Output accuracy curve points CSV path")
    args = parser.parse_args()

    method_paths: dict[str, Path] = {}
    for spec in args.method:
        label, path = _parse_method(spec)
        method_paths[label] = path

    if not method_paths:
        while True:
            raw = input("Method (LABEL=PATH, empty to stop): ").strip()
            if not raw:
                break
            label, path = _parse_method(raw)
            method_paths[label] = path

    if not method_paths:
        raise SystemExit("At least one method is required")

    required = {
        name
        for _, members in CATEGORIES
        for name in members
    }
    missing = sorted(required - set(method_paths))
    if missing:
        raise SystemExit(
            "Missing --method entries for labels required by CATEGORIES: "
            + ", ".join(missing)
        )

    figure_path = (
        _resolve(args.figure) if args.figure else _resolve(_prompt("Output figure path"))
    )
    points_path = (
        _resolve(args.points) if args.points else _resolve(_prompt("Output points CSV path"))
    )

    render(method_paths, figure_path, points_path)


if __name__ == "__main__":
    main()
