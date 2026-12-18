"""Create paper analysis figures for GeoVerdict-Bench.

This script corresponds to the main paper's Analysis discussion and the
supplementary Additional Results figures for paired error migration,
reasoning-process statistics, and the case-study trace.
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import textwrap
from collections import Counter
from pathlib import Path

import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np
from matplotlib import font_manager
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.lines import Line2D
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch
from PIL import Image
from scipy.stats import spearmanr

ROOT = Path(__file__).resolve().parent.parent
BASELINE_KEY = "qwen3.6-35b-a3b"

NAVY = "#17324D"
BLUE = "#2878B5"
TEAL = "#1B9E77"
ORANGE = "#E67E22"
RED = "#B07A2A"
PURPLE = "#7E57C2"
GOLD = "#D7A928"
GREY = "#7A8793"
LIGHT_GREY = "#E9EEF2"
GREEN = "#2A9D67"


def _resolve(p: str) -> Path:
    path = Path(p)
    return path if path.is_absolute() else ROOT / path


def _prompt(prompt: str) -> str:
    raw = input(f"{prompt}: ").strip()
    if not raw:
        raise SystemExit("Path cannot be empty")
    return raw


def configure_style() -> None:
    times_paths = [
        Path(r"C:\Windows\Fonts\times.ttf"),
        Path(r"C:\Windows\Fonts\timesbd.ttf"),
        Path(r"C:\Windows\Fonts\timesi.ttf"),
        Path(r"C:\Windows\Fonts\timesbi.ttf"),
        Path(r"C:\Windows\Fonts\msyh.ttc"),
        Path(r"C:\Windows\Fonts\msyhbd.ttc"),
    ]
    for font_path in times_paths:
        if font_path.is_file():
            font_manager.fontManager.addfont(str(font_path))
    family = "Times New Roman"
    mpl.rcParams.update(
        {
            "font.family": "serif",
            "font.serif": [family, "Microsoft YaHei"],
            "font.size": 12.5,
            "axes.titlesize": 14.5,
            "axes.titleweight": "bold",
            "axes.labelsize": 13.0,
            "axes.labelweight": "bold",
            "xtick.labelsize": 12.5,
            "ytick.labelsize": 12.5,
            "axes.edgecolor": "#A8B2BA",
            "axes.linewidth": 0.7,
            "xtick.color": "#41505C",
            "ytick.color": "#41505C",
            "text.color": NAVY,
            "axes.labelcolor": NAVY,
            "figure.facecolor": "white",
            "axes.facecolor": "white",
            "savefig.facecolor": "white",
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
            "mathtext.fontset": "custom",
            "mathtext.rm": family,
            "mathtext.it": f"{family}:italic",
            "mathtext.bf": f"{family}:bold",
        }
    )


def benchmark_ids(manifest: Path) -> set[str]:
    with manifest.open("r", encoding="utf-8-sig", newline="") as handle:
        rows = csv.DictReader(handle)
        ids = {row["image_id"] for row in rows}
    if len(ids) != 400:
        raise ValueError(f"Expected 400 images, found {len(ids)}")
    return ids


def run_directories(ids: set[str], manifest: Path, runs_root: Path) -> dict[str, Path]:
    result = {}
    with manifest.open("r", encoding="utf-8-sig", newline="") as handle:
        for row in csv.DictReader(handle):
            image_id = row["image_id"]
            if image_id not in ids:
                continue
            path = runs_root / row["run_id"]
            if not (path / "evolution_log.json").is_file():
                raise FileNotFoundError(f"Missing evolution log for {image_id}: {path}")
            result[image_id] = path
    if len(result) != len(ids):
        raise ValueError(
            f"Expected run directories for {len(ids)} images, found {len(result)}"
        )
    return result


def issue_label(raw: str | None) -> str:
    mapping = {
        "CYCLE": "Cycle",
        "FACTUAL": "Conflict",
        "CONFLICT": "Conflict",
        "PEER_TIE": "Tie",
        "TIE": "Tie",
        "RESOLUTION": "Refine",
        "REFINE": "Refine",
        "SEMANTIC_AUDIT": "Audit",
    }
    return mapping.get(str(raw or "").upper(), "Other")


def load_dynamics(
    ids: set[str], manifest: Path, runs_root: Path
) -> tuple[list[dict], dict[str, dict]]:
    runs = run_directories(ids, manifest, runs_root)
    records: list[dict] = []
    by_image: dict[str, dict] = {}
    for image_id, folder in sorted(runs.items()):
        with (folder / "evolution_log.json").open("r", encoding="utf-8") as handle:
            payload = json.load(handle)
        rounds = payload.get("rounds") or []
        round_records = []
        burden = Counter()
        for index, item in enumerate(rounds):
            issues = item.get("open_issues") or []
            unique = {}
            for issue in issues:
                key = str(issue.get("key") or json.dumps(issue, sort_keys=True, ensure_ascii=False))
                unique[key] = issue_label(issue.get("issue_type"))
            counts = Counter(unique.values())
            burden.update({k: v for k, v in counts.items() if k != "Audit"})
            rec = {
                "image_id": image_id,
                "round_index": index,
                "round": int(item.get("round_number") or index + 1),
                "progress": index / max(1, len(rounds) - 1),
                "nodes": len(item.get("nodes") or []),
                "edges": len(item.get("edges") or []),
                "issues": counts,
                "issue_total": sum(counts.values()),
                "core_issue_total": sum(v for k, v in counts.items() if k != "Audit"),
                "chosen_action": item.get("chosen_action") or item.get("agent_action") or "",
            }
            records.append(rec)
            round_records.append(rec)
        by_image[image_id] = {
            "round_count": len(rounds),
            "rounds": round_records,
            "issue_burden": sum(burden.values()),
            "issue_breakdown": burden,
            "converged": bool(rounds and not (rounds[-1].get("open_issues") or [])),
        }
    if len(by_image) != 400:
        raise ValueError(f"Expected dynamics for 400 images, found {len(by_image)}")
    return records, by_image


def aligned_distances(
    ids: set[str], manifest: Path, direct_results: Path
) -> dict[str, dict[str, float]]:
    with manifest.open("r", encoding="utf-8-sig", newline="") as handle:
        geoverdict = {
            row["image_id"]: float(row["distance_km"])
            for row in csv.DictReader(handle)
            if row["image_id"] in ids
        }
    with direct_results.open("r", encoding="utf-8-sig", newline="") as handle:
        baseline = {
            row["image_id"]: float(row["distance_km"])
            for row in csv.DictReader(handle)
            if row["image_id"] in ids
        }
    if set(geoverdict) != ids or set(baseline) != ids:
        raise ValueError("Main and direct-prompting distance files must cover the same 400 images")
    return {
        image_id: {
            "geoverdict": geoverdict[image_id],
            "baseline": baseline[image_id],
        }
        for image_id in sorted(ids)
    }


def panel_label(ax: plt.Axes, label: str) -> None:
    ax.text(
        -0.15,
        1.07,
        label,
        transform=ax.transAxes,
        fontsize=15.5,
        fontweight="bold",
        color=NAVY,
        va="top",
    )


def clean_axes(ax: plt.Axes, grid_axis: str = "y") -> None:
    ax.spines[["top", "right"]].set_visible(False)
    ax.grid(axis=grid_axis, color=LIGHT_GREY, linewidth=0.8, zorder=0)
    ax.set_axisbelow(True)


def save_figure(fig: plt.Figure, stem: str, output_dir: Path) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_dir / f"{stem}.png", dpi=300, bbox_inches="tight", pad_inches=0.08)
    fig.savefig(output_dir / f"{stem}.pdf", bbox_inches="tight", pad_inches=0.08)
    plt.close(fig)


def plot_dynamics(
    records: list[dict], by_image: dict[str, dict], output_dir: Path
) -> None:
    fig, axes = plt.subplots(2, 2, figsize=(12.4, 7.6), constrained_layout=True)
    fig.suptitle(
        "GeoVerdict reasoning dynamics on GeoVerdict-Bench (N=400)",
        fontsize=15,
        fontweight="bold",
        x=0.51,
    )

    # A: stopping-step distribution plus empirical CDF.
    ax = axes[0, 0]
    steps = np.asarray([v["round_count"] for v in by_image.values()], dtype=int)
    bins = np.arange(steps.min() - 0.5, steps.max() + 1.5, 1)
    ax.hist(steps, bins=bins, color=BLUE, alpha=0.85, edgecolor="white", linewidth=0.5)
    ax.set_xlabel("Recorded reasoning rounds")
    ax.set_ylabel("Images")
    clean_axes(ax)
    cdf_ax = ax.twinx()
    xs = np.sort(steps)
    ys = np.arange(1, len(xs) + 1) / len(xs) * 100
    cdf_ax.step(xs, ys, where="post", color=RED, linewidth=2.0)
    cdf_ax.set_ylabel("Cumulative runs (%)", color=RED)
    cdf_ax.tick_params(axis="y", colors=RED)
    cdf_ax.spines["top"].set_visible(False)
    median = int(np.median(steps))
    p90 = int(np.ceil(np.percentile(steps, 90)))
    ax.axvline(median, color=NAVY, linestyle="--", linewidth=1.0)
    ax.text(
        0.03,
        0.94,
        f"median={median}  ·  p90={p90}  ·  issue-free final state={np.mean([v['converged'] for v in by_image.values()]):.1%}",
        transform=ax.transAxes,
        va="top",
        fontsize=8.8,
        bbox={"boxstyle": "round,pad=0.3", "fc": "white", "ec": LIGHT_GREY},
    )
    ax.set_title("Stopping behavior")
    panel_label(ax, "A")

    # B: unique issue instances, deduplicated within an image/round.
    ax = axes[0, 1]
    issue_counts = Counter()
    for rec in records:
        issue_counts.update(rec["issues"])
    order = ["Conflict", "Tie", "Refine", "Cycle"]
    colors = [ORANGE, GOLD, TEAL, PURPLE]
    values = np.asarray([issue_counts.get(k, 0) for k in order], dtype=float)
    total = max(values.sum(), 1)
    bars = ax.barh(order[::-1], values[::-1] / total * 100, color=colors[::-1], height=0.62)
    for bar, value in zip(bars, values[::-1]):
        ax.text(
            bar.get_width() + 0.5,
            bar.get_y() + bar.get_height() / 2,
            f"{value / total * 100:.1f}%  ({int(value):,})",
            va="center",
            fontsize=8.5,
        )
    ax.set_xlabel("Share of recorded core issue instances (%)")
    ax.set_title("Open-issue composition")
    clean_axes(ax, "x")
    panel_label(ax, "B")

    # C: graph growth over normalized trajectory with IQR ribbons.
    ax = axes[1, 0]
    grid = np.linspace(0, 1, 21)
    node_samples = [[] for _ in grid]
    edge_samples = [[] for _ in grid]
    for info in by_image.values():
        rr = info["rounds"]
        for j, p in enumerate(grid):
            idx = int(round(p * max(0, len(rr) - 1)))
            node_samples[j].append(rr[idx]["nodes"])
            edge_samples[j].append(rr[idx]["edges"])

    def summary(samples: list[list[int]]) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        arr = np.asarray(samples, dtype=float)
        return np.median(arr, axis=1), np.percentile(arr, 25, axis=1), np.percentile(arr, 75, axis=1)

    n_med, n_lo, n_hi = summary(node_samples)
    e_med, e_lo, e_hi = summary(edge_samples)
    ax.fill_between(grid * 100, n_lo, n_hi, color=BLUE, alpha=0.15)
    ax.plot(grid * 100, n_med, color=BLUE, linewidth=2.2, label="Nodes")
    ax.fill_between(grid * 100, e_lo, e_hi, color=PURPLE, alpha=0.13)
    ax.plot(grid * 100, e_med, color=PURPLE, linewidth=2.2, label="Edges")
    ax.set_xlabel("Normalized reasoning progress (%)")
    ax.set_ylabel("Graph size (median; IQR ribbon)")
    ax.set_title("CSG growth across the trajectory")
    ax.legend(frameon=False, ncol=2, loc="upper left")
    clean_axes(ax)
    panel_label(ax, "C")

    # D: issue-load resolution and percentage of issue-free states.
    ax = axes[1, 1]
    load_samples = [[] for _ in grid]
    issue_free = [[] for _ in grid]
    for info in by_image.values():
        rr = info["rounds"]
        for j, p in enumerate(grid):
            idx = int(round(p * max(0, len(rr) - 1)))
            load = rr[idx]["core_issue_total"]
            load_samples[j].append(load)
            issue_free[j].append(load == 0)
    load_arr = np.asarray(load_samples, dtype=float)
    med = np.median(load_arr, axis=1)
    hi = np.percentile(load_arr, 75, axis=1)
    ax.fill_between(grid * 100, med, hi, color=ORANGE, alpha=0.18)
    ax.plot(grid * 100, med, color=ORANGE, linewidth=2.2, label="Median core issue load")
    ax.set_xlabel("Normalized reasoning progress (%)")
    ax.set_ylabel("Open core issues")
    clean_axes(ax)
    ax2 = ax.twinx()
    free = np.mean(np.asarray(issue_free, dtype=float), axis=1) * 100
    ax2.plot(grid * 100, free, color=TEAL, linewidth=2.2, label="Issue-free runs")
    ax2.set_ylabel("Issue-free states (%)", color=TEAL)
    ax2.tick_params(axis="y", colors=TEAL)
    ax2.spines["top"].set_visible(False)
    lines = ax.get_lines() + ax2.get_lines()
    ax.legend(lines, [line.get_label() for line in lines], frameon=False, loc="center left")
    ax.set_title("Issue resolution over time")
    panel_label(ax, "D")

    fig.text(
        0.5,
        -0.015,
        "Issue instances are deduplicated by issue key within each image and round; ribbons show the interquartile range across images.",
        ha="center",
        fontsize=8.3,
        color=GREY,
    )
    save_figure(fig, "fig_reasoning_dynamics_n400", output_dir)


def error_bucket(value: float) -> int:
    if value <= 1:
        return 0
    if value <= 25:
        return 1
    if value <= 200:
        return 2
    if value <= 750:
        return 3
    return 4


def piecewise_log_distance(values: np.ndarray) -> np.ndarray:
    """Map [1,25], [25,200], [200,750], [750,2500] to equal quarters."""

    anchors = np.asarray([1.0, 25.0, 200.0, 750.0, 2500.0])
    clipped = np.clip(np.asarray(values, dtype=float), anchors[0], anchors[-1])
    interval = np.searchsorted(anchors, clipped, side="right") - 1
    interval = np.clip(interval, 0, len(anchors) - 2)
    left = anchors[interval]
    right = anchors[interval + 1]
    local = np.log(clipped / left) / np.log(right / left)
    return (interval + local) / 4.0


def bootstrap_mean_ci(values: np.ndarray, seed: int = 7) -> tuple[float, float, float]:
    rng = np.random.default_rng(seed)
    samples = rng.choice(values, size=(2000, len(values)), replace=True).mean(axis=1)
    return float(values.mean()), float(np.percentile(samples, 2.5)), float(np.percentile(samples, 97.5))


def plot_error_migration(
    distances: dict[str, dict[str, float]],
    by_image: dict[str, dict],
    output_dir: Path,
) -> None:
    ids = sorted(distances)
    baseline = np.asarray([distances[i]["baseline"] for i in ids])
    gv = np.asarray([distances[i]["geoverdict"] for i in ids])
    log_base = np.log10(baseline)
    log_gv = np.log10(gv)
    gain = log_base - log_gv
    piece_base = piecewise_log_distance(baseline)
    piece_gv = piecewise_log_distance(gv)

    fig = plt.figure(figsize=(13.8, 4.8), constrained_layout=True)
    gs = fig.add_gridspec(
        1,
        6,
        width_ratios=[1, 0.075, 1, 0.075, 1, 0.025],
        wspace=0.05,
    )

    def add_dual_colorbar(
        parent_ax,
        norm,
        green_cmap,
        grey_cmap,
        label,
    ):
        """Add equal-height Geo/Direct color scales with one shared tick axis."""

        green_cax = parent_ax.inset_axes([1.035, 0.0, 0.024, 1.0])
        grey_cax = parent_ax.inset_axes([1.059, 0.0, 0.024, 1.0])
        green_bar = fig.colorbar(
            mpl.cm.ScalarMappable(norm=norm, cmap=green_cmap),
            cax=green_cax,
        )
        grey_bar = fig.colorbar(
            mpl.cm.ScalarMappable(norm=norm, cmap=grey_cmap),
            cax=grey_cax,
        )
        green_bar.set_ticks([])
        green_bar.ax.tick_params(
            left=False,
            right=False,
            labelleft=False,
            labelright=False,
        )
        grey_bar.ax.yaxis.set_ticks_position("right")
        grey_bar.ax.yaxis.set_label_position("right")
        grey_bar.ax.tick_params(labelsize=11.2, pad=2)
        grey_bar.set_label(label, fontsize=10.5, labelpad=3)
        return green_bar, grey_bar

    # A: paired log-distance density.
    ax = fig.add_subplot(gs[0, 0])
    direct_cmap = LinearSegmentedColormap.from_list(
        "direct_density", ["#F7F0D9", "#E6D29B", "#C5A452"]
    )
    geoverdict_cmap = LinearSegmentedColormap.from_list(
        "geoverdict_density", ["#BFE3CF", "#68B88B", "#1B7A4B"]
    )
    ax.fill_between([0, 1], [0, 1], [0, 0], color="white", zorder=0)
    ax.fill_between([0, 1], [1, 1], [0, 1], color="white", zorder=0)
    direct_mask = gv > baseline
    geoverdict_mask = gv < baseline
    direct_hexbin = ax.hexbin(
        1 - piece_gv[direct_mask],
        1 - piece_base[direct_mask],
        gridsize=25,
        extent=(0, 1, 0, 1),
        mincnt=1,
        cmap=direct_cmap,
        linewidths=0.15,
        zorder=2,
    )
    geoverdict_hexbin = ax.hexbin(
        1 - piece_gv[geoverdict_mask],
        1 - piece_base[geoverdict_mask],
        gridsize=25,
        extent=(0, 1, 0, 1),
        mincnt=1,
        cmap=geoverdict_cmap,
        linewidths=0.15,
        zorder=2,
    )
    direct_density = direct_hexbin.get_array()
    geoverdict_density = geoverdict_hexbin.get_array()
    density_max = int(
        max(
            float(direct_density.max()) if direct_density.size else 1,
            float(geoverdict_density.max()) if geoverdict_density.size else 1,
        )
    )
    density_norm = mpl.colors.Normalize(vmin=1, vmax=density_max)
    direct_hexbin.set_norm(density_norm)
    geoverdict_hexbin.set_norm(density_norm)
    add_dual_colorbar(
        ax,
        density_norm,
        geoverdict_cmap,
        direct_cmap,
        "Images / hex",
    )
    ax.plot([0, 1], [0, 1], color=GREY, linestyle="--", linewidth=1.2, zorder=3)
    tick_pos = np.linspace(0, 1, 5)
    tick_labels = ["2500", "750", "200", "25", "1"]
    ax.set_xticks(tick_pos, tick_labels)
    ax.set_yticks(tick_pos, tick_labels)
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.set_box_aspect(1)
    ax.set_xlabel("GeoVerdict error (km; smaller to the right)")
    ax.set_ylabel("Direct VLM error (km; smaller upward)")
    ax.set_title("Paired geodesic error")
    improved = int(np.count_nonzero(gv < baseline))
    worsened = int(np.count_nonzero(gv > baseline))
    median_ratio = float(np.median((baseline + 1) / (gv + 1)))
    ax.text(
        0.96,
        0.08,
        (
            f"GEOVERDICT BETTER\n"
            f"{improved}/400 images ({improved / len(ids):.1%})\n"
            f"median error ratio: {median_ratio:.2f}×"
        ),
        transform=ax.transAxes,
        ha="right",
        va="bottom",
        fontsize=10.2,
        fontweight="bold",
        color=GREEN,
        bbox={"boxstyle": "round,pad=0.3", "fc": "white", "ec": "#A8D8C0", "alpha": 0.92},
        zorder=4,
    )
    ax.text(
        0.04,
        0.96,
        f"DIRECT BETTER\n{worsened}/400 images ({worsened / len(ids):.1%})",
        transform=ax.transAxes,
        ha="left",
        va="top",
        fontsize=10.2,
        fontweight="bold",
        color="#9A7828",
        bbox={"boxstyle": "round,pad=0.28", "fc": "#FFFDF7", "ec": "#E0C985", "alpha": 0.94},
        zorder=4,
    )
    panel_label(ax, "A")

    # B: direction-aware transition matrix with raw counts and row percentages.
    ax = fig.add_subplot(gs[0, 2])
    matrix = np.zeros((5, 5), dtype=int)
    for b, g in zip(baseline, gv):
        matrix[error_bucket(b), error_bucket(g)] += 1
    row_pct = matrix / np.maximum(matrix.sum(axis=1, keepdims=True), 1) * 100
    finer = sum(matrix[i, j] for i in range(5) for j in range(5) if j < i)
    same = int(np.trace(matrix))
    coarser = sum(matrix[i, j] for i in range(5) for j in range(5) if j > i)
    cell_colors = np.ones((5, 5, 4), dtype=float)
    max_count = max(1, int(matrix.max()))
    for i in range(5):
        for j in range(5):
            base_color = GREEN if j < i else GREY if j > i else BLUE
            strength = 0.0 if matrix[i, j] == 0 else 0.18 + 0.72 * math.sqrt(matrix[i, j] / max_count)
            rgb = np.asarray(mpl.colors.to_rgb(base_color))
            cell_colors[i, j, :3] = (1 - strength) + strength * rgb
    # Reverse both error-bin axes so smaller errors point right/up.
    ax.imshow(np.flip(cell_colors, axis=(0, 1)), origin="lower", aspect="equal")
    labels = [">750", "200–750", "25–200", "1–25", "≤1"]
    ax.set_xticks(range(5), labels, rotation=35, ha="right")
    ax.set_yticks(range(5), labels)
    ax.set_xlabel("GeoVerdict error bin (smaller to the right)")
    ax.set_ylabel("Direct VLM error bin (smaller upward)")
    ax.set_title("Error-bin migration")
    ax.set_box_aspect(1)
    for i in range(5):
        for j in range(5):
            strength = 0.0 if matrix[i, j] == 0 else 0.18 + 0.72 * math.sqrt(matrix[i, j] / max_count)
            color = "white" if strength > 0.62 else NAVY
            ax.text(4 - j, 4 - i, f"{matrix[i,j]}\n{row_pct[i,j]:.0f}%", ha="center", va="center", fontsize=11.0, color=color)
    ax.set_xticks(np.arange(-0.5, 5, 1), minor=True)
    ax.set_yticks(np.arange(-0.5, 5, 1), minor=True)
    ax.grid(which="minor", color="white", linewidth=1.5)
    ax.tick_params(which="minor", bottom=False, left=False)
    count_norm = mpl.colors.PowerNorm(gamma=0.5, vmin=0, vmax=max_count)
    geoverdict_count_cmap = LinearSegmentedColormap.from_list(
        "geoverdict_count", ["#F2F4F5", GREEN]
    )
    direct_count_cmap = LinearSegmentedColormap.from_list(
        "direct_count", ["#F2F4F5", GREY]
    )
    add_dual_colorbar(
        ax,
        count_norm,
        geoverdict_count_cmap,
        direct_count_cmap,
        "Images / cell",
    )
    panel_label(ax, "B")

    # C: paired gain by recorded issue burden quartile.
    ax = fig.add_subplot(gs[0, 4])
    burden = np.asarray([by_image[i]["issue_burden"] for i in ids], dtype=float)
    order = np.argsort(np.argsort(burden))
    quartile = np.minimum(order * 4 // len(order), 3)
    positions = np.arange(4)
    stats = []
    rates = []
    ranges = []
    for q in positions:
        values = gain[quartile == q]
        stats.append(bootstrap_mean_ci(values, seed=17 + int(q)))
        rates.append(np.mean(values > 0) * 100)
        bq = burden[quartile == q]
        ranges.append(f"{int(bq.min())}–{int(bq.max())}")
    means = np.asarray([s[0] for s in stats])
    lo = np.asarray([s[1] for s in stats])
    hi = np.asarray([s[2] for s in stats])
    ymax = float(hi.max() * 1.14)
    ax.axhspan(0, ymax, color="#EFF8F3", zorder=0)
    ax.axhline(0, color=GREY, linewidth=1.0)
    bars = ax.bar(
        positions,
        means,
        color=["#BFE3D2", "#86C8AA", "#49A97D", GREEN],
        width=0.68,
        zorder=2,
    )
    ax.errorbar(
        positions,
        means,
        yerr=[means - lo, hi - means],
        fmt="none",
        ecolor=GREY,
        capsize=4,
        linewidth=1.3,
        zorder=3,
    )
    for index, (bar, rate) in enumerate(zip(bars, rates)):
        label_x = bar.get_x() + bar.get_width() / 2 + (0.06 if index == 0 else 0.0)
        ax.text(
            label_x,
            hi[index] + ymax * 0.012,
            f"{rate:.0f}% improved",
            ha="center",
            va="bottom",
            fontsize=10.5,
            fontweight="bold",
            color=NAVY,
            zorder=4,
        )
    ax.set_xticks(positions, [f"Q{i+1}\n{ranges[i]}" for i in positions], fontsize=12.0)
    ax.set_ylim(0, ymax)
    ax.set_box_aspect(1)
    ax.set_ylabel("Mean log10 error reduction\n(positive = GeoVerdict better)")
    ax.set_title("Positive gain in every burden quartile")
    clean_axes(ax)
    rho, p = spearmanr(burden, gain)
    ax.set_xlabel(
        "Core issue burden quartile (recorded events)\n"
        f"No monotonic trend: Spearman ρ={rho:.2f}, p={p:.2g}"
    )
    panel_label(ax, "C")
    fig.add_subplot(gs[0, 5]).axis("off")

    save_figure(fig, "fig_error_migration_n400", output_dir)


def shortened(text: str, width: int = 34) -> str:
    clean = " ".join(str(text).split())
    if len(clean) <= width:
        return clean
    return clean[: width - 1] + "…"


def find_original(image_id: str, images_dir: Path) -> Path:
    matches = list(images_dir.glob(f"{image_id}.*"))
    if not matches:
        raise FileNotFoundError(image_id)
    return matches[0]


def location_label(hyp: dict) -> str:
    path = [str(x) for x in hyp.get("geo_path") or [] if x]
    if not path:
        return hyp.get("id", "hyp")
    if len(path) > 2:
        path = path[-2:]
    return " / ".join(path)


def case_location_label(hyp_id: str, hyp: dict) -> str:
    labels = {
        "rb_0": "Shanghai",
        "rb_1": "Jiangsu",
        "rb_2": "Zhejiang",
        "disc_0": "Beijing decoy",
        "refined_0": "Caolu / Pudong, Shanghai",
    }
    return labels.get(hyp_id, location_label(hyp))


def case_observation_label(value: object) -> str:
    text = str(value or "")
    replacements = {
        "上海银行": "Bank of Shanghai",
        "高桌汇桌球俱乐部": "Gao Zhuo Hui Billiards Club",
        "恒越荣欣广场": "Hengyue Rongxin Plaza",
        "上海市": "Shanghai",
        "北京市": "Beijing",
        "浦东新区": "Pudong New Area",
        "曹路镇": "Caolu Town",
        "西铁营万达广场店": "Xitieying Wanda Plaza branch",
        "黄金回收": "gold-recycling POI",
        "魔都": "Magic City",
        "中国": "China",
    }
    for source, target in replacements.items():
        text = text.replace(source, target)
    return " ".join(text.encode("ascii", "ignore").decode().split())


def draw_case_graph(ax: plt.Axes, results: dict) -> None:
    csg = results["csg"]
    nodes = {node["id"]: node for node in csg.get("nodes") or []}
    edges = [edge for edge in csg.get("edges") or [] if edge.get("active", True)]
    hyps = {hyp["id"]: hyp for hyp in results.get("hypotheses") or []}
    final_id = "refined_0" if "refined_0" in hyps else next(iter(hyps))
    rejected = [hid for hid, hyp in hyps.items() if str(hyp.get("status")).upper() == "REJECTED"]
    root = [hid for hid in hyps if hid.startswith("rb_")]
    shown_hyps = list(dict.fromkeys(root[:5] + rejected[:3] + [final_id]))
    decisive_obs = []
    for edge in edges:
        if edge.get("target") in set(rejected + [final_id]) and edge.get("etype") in {"Supports", "Refutes"}:
            decisive_obs.append(edge.get("source"))
    decisive_obs = list(dict.fromkeys(x for x in decisive_obs if x in nodes))[:8]

    # Positions: evidence on the left, hypotheses on the right.
    obs_y = np.linspace(0.88, 0.12, max(len(decisive_obs), 1))
    hyp_y = np.linspace(0.9, 0.1, max(len(shown_hyps), 1))
    pos = {oid: (0.18, float(y)) for oid, y in zip(decisive_obs, obs_y)}
    pos.update({hid: (0.80, float(y)) for hid, y in zip(shown_hyps, hyp_y)})

    for edge in edges:
        source, target = edge.get("source"), edge.get("target")
        etype = edge.get("etype")
        if source not in pos or target not in pos:
            continue
        color = {"Supports": TEAL, "Refutes": RED, "Dominates": PURPLE}.get(etype, GREY)
        style = "-" if etype != "Dominates" else "--"
        patch = FancyArrowPatch(
            pos[source],
            pos[target],
            arrowstyle="-|>",
            mutation_scale=8,
            linewidth=1.2,
            linestyle=style,
            color=color,
            alpha=0.74,
            connectionstyle="arc3,rad=0.05" if etype != "Dominates" else "arc3,rad=0.16",
            zorder=1,
        )
        ax.add_patch(patch)

    for oid in decisive_obs:
        node = nodes[oid]
        x, y = pos[oid]
        cue = node.get("cue_type") or "observation"
        confidence = str(node.get("confidence_level") or "").title()
        raw_label = shortened(case_observation_label(node.get("semantics") or oid), 54)
        label = "\n".join(textwrap.wrap(raw_label, 28)[:2])
        box = FancyBboxPatch(
            (x - 0.15, y - 0.037),
            0.30,
            0.074,
            boxstyle="round,pad=0.008,rounding_size=0.012",
            fc="#F5FAFC",
            ec=BLUE,
            lw=0.9,
            zorder=2,
        )
        ax.add_patch(box)
        ax.text(x, y + 0.012, label, ha="center", va="center", fontsize=6.2, linespacing=0.92, zorder=3)
        ax.text(x, y - 0.023, f"{cue} · {confidence}", ha="center", va="center", fontsize=5.9, color=GREY, zorder=3)

    for hid in shown_hyps:
        hyp = hyps[hid]
        x, y = pos[hid]
        status = str(hyp.get("status") or "").upper()
        if hid == final_id:
            fc, ec, lw = "#E6F5EE", GREEN, 1.8
        elif status == "REJECTED":
            fc, ec, lw = "#F2F1ED", RED, 1.3
        else:
            fc, ec, lw = "#F3F0FA", PURPLE, 0.9
        box = FancyBboxPatch(
            (x - 0.145, y - 0.038),
            0.29,
            0.076,
            boxstyle="round,pad=0.008,rounding_size=0.013",
            fc=fc,
            ec=ec,
            lw=lw,
            zorder=2,
        )
        ax.add_patch(box)
        ax.text(x, y + 0.012, shortened(case_location_label(hid, hyp), 26), ha="center", va="center", fontsize=7.1, fontweight="bold", zorder=3)
        marker = "FINAL" if hid == final_id else status
        ax.text(x, y - 0.023, marker, ha="center", va="center", fontsize=6.0, color=ec, zorder=3)

    ax.text(0.18, 0.985, "Decisive observations", ha="center", va="top", fontsize=8.5, fontweight="bold")
    ax.text(0.80, 0.985, "Location hypotheses", ha="center", va="top", fontsize=8.5, fontweight="bold")
    handles = [
        Line2D([0], [0], color=TEAL, lw=1.8, label="support"),
        Line2D([0], [0], color=RED, lw=1.8, label="refute"),
        Line2D([0], [0], color=PURPLE, lw=1.8, ls="--", label="priority"),
    ]
    ax.legend(handles=handles, loc="lower center", bbox_to_anchor=(0.5, -0.035), ncol=3, frameon=False, fontsize=7.2)
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.axis("off")


def plot_case_study(
    distances: dict[str, dict[str, float]],
    runs_root: Path,
    case_id: str,
    images_dir: Path,
    output_dir: Path,
) -> None:
    folder = next(runs_root.glob(f"{case_id}_run_*"))
    with (folder / "result.json").open("r", encoding="utf-8") as handle:
        payload = json.load(handle)
    results = payload["results"]
    with (folder / "evolution_log.json").open("r", encoding="utf-8") as handle:
        evolution = json.load(handle)

    fig = plt.figure(figsize=(13.3, 8.1), constrained_layout=True)
    gs = fig.add_gridspec(3, 12, height_ratios=[0.9, 0.74, 2.25])
    d = distances[case_id]
    fig.suptitle(
        f"Case study: local text evidence rejects a false POI match and narrows the verdict to Shanghai\n"
        f"Direct VLM error {d['baseline']:.0f} km  →  GeoVerdict error {d['geoverdict']:.1f} km",
        fontsize=14.2,
        fontweight="bold",
    )

    # Original image.
    ax_orig = fig.add_subplot(gs[0:2, 0:4])
    image = Image.open(find_original(case_id, images_dir)).convert("RGB")
    ax_orig.imshow(image)
    ax_orig.axis("off")
    ax_orig.set_title("Input image", fontsize=10.5, loc="left")
    panel_label(ax_orig, "A")

    # Five semantic slices in a compact nested grid.
    cache = runs_root / "image_caches" / case_id / "vl_slices"
    slice_grid = gs[0:2, 4:12].subgridspec(2, 3, wspace=0.08, hspace=0.16)
    slice_cells = [(0, 0), (0, 1), (0, 2), (1, 0), (1, slice(1, 3))]
    for index, cell in enumerate(slice_cells):
        ax = fig.add_subplot(slice_grid[cell])
        path = cache / f"part_{index + 1:02d}.png"
        if path.is_file():
            ax.imshow(Image.open(path).convert("RGB"))
        ax.axis("off")
        ax.set_title(f"Slice {index + 1}", fontsize=8.2, pad=1.5)

    # Decisive evidence graph.
    ax_graph = fig.add_subplot(gs[2, 0:8])
    draw_case_graph(ax_graph, results)
    ax_graph.set_title("Final auditable evidence subgraph", loc="left")
    panel_label(ax_graph, "B")

    # Compact decision timeline.
    ax_trace = fig.add_subplot(gs[2, 8:12])
    ax_trace.axis("off")
    rounds = evolution.get("rounds") or []
    milestones = [
        (1, "Locator", "Shanghai, Jiangsu, and Zhejiang remain tied", BLUE),
        (2, "Scout", "Five crops expose 021, local-bank, and storefront cues", GOLD),
        (3, "Locator", "Exact Shanghai POI conflicts with a generic Beijing KFC match", PURPLE),
        (4, "Critic", "Specific local evidence rejects the Beijing decoy", TEAL),
        (5, "Critic", "Consistent Shanghai evidence resolves the peer tie", NAVY),
        (6, "Verdict", "Caolu, Pudong retained; geodesic error 0.20 km", GREEN),
    ]
    y_positions = np.linspace(0.88, 0.16, len(milestones))
    ax_trace.plot([0.12, 0.12], [0.14, 0.91], color="#CAD3DA", linewidth=2.2, transform=ax_trace.transAxes)
    for (round_no, role, detail, color), y in zip(milestones, y_positions):
        ax_trace.scatter([0.12], [y], s=85, color=color, edgecolor="white", linewidth=1.2, transform=ax_trace.transAxes, zorder=3)
        ax_trace.text(0.18, y + 0.025, f"Round {round_no} · {role}", transform=ax_trace.transAxes, fontsize=8.6, fontweight="bold", va="center")
        ax_trace.text(0.18, y - 0.026, "\n".join(textwrap.wrap(detail, 38)), transform=ax_trace.transAxes, fontsize=7.4, color="#53626D", va="center")
    ax_trace.set_title("Decision trace", loc="left")
    panel_label(ax_trace, "C")
    ax_trace.text(
        0.02,
        0.02,
        "Node status   green final   ·   ochre rejected   ·   purple candidate",
        transform=ax_trace.transAxes,
        fontsize=7.2,
        color=GREY,
        bbox={"boxstyle": "round,pad=0.3", "fc": "#FAFBFC", "ec": LIGHT_GREY},
    )

    save_figure(fig, "fig_csg_case_study", output_dir)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", help="N=400 benchmark run_manifest.csv path")
    parser.add_argument("--runs-root", help="benchmark runs root directory")
    parser.add_argument("--direct-results", help="direct-prompting baseline results.csv path")
    parser.add_argument("--case-id", help="case study image identifier")
    parser.add_argument("--images-dir", help="benchmark images directory for the case study")
    parser.add_argument("--output-dir", help="output directory for figures")
    args = parser.parse_args()

    manifest = (
        _resolve(args.manifest) if args.manifest else _resolve(_prompt("benchmark run_manifest.csv path"))
    )
    runs_root = (
        _resolve(args.runs_root) if args.runs_root else _resolve(_prompt("benchmark runs root directory"))
    )
    direct_results = (
        _resolve(args.direct_results)
        if args.direct_results
        else _resolve(_prompt("direct-prompting baseline results.csv path"))
    )
    case_id = args.case_id if args.case_id else _prompt("case study image identifier")
    images_dir = (
        _resolve(args.images_dir) if args.images_dir else _resolve(_prompt("benchmark images directory"))
    )
    output_dir = (
        _resolve(args.output_dir) if args.output_dir else _resolve(_prompt("output directory"))
    )

    configure_style()
    ids = benchmark_ids(manifest)
    records, by_image = load_dynamics(ids, manifest, runs_root)
    distances = aligned_distances(ids, manifest, direct_results)
    plot_dynamics(records, by_image, output_dir)
    plot_error_migration(distances, by_image, output_dir)
    plot_case_study(distances, runs_root, case_id, images_dir, output_dir)
    print(f"Wrote figures to {output_dir}")


if __name__ == "__main__":
    main()
