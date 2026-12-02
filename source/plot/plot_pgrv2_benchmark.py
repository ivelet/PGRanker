#!/usr/bin/env python3
"""Generate one three-panel Benchmark-277 manuscript figure for three-seed PGRv2.

The fixed external baselines occur once in the aggregated per-case table,
whereas PhenGeneRanker occurs once for each of seeds 42, 43, and 44. Recall is
therefore computed within each method/seed first and then averaged across
seeds. MRR and median-rank values are read from the canonical numeric summary
created by ``reproduce_all_manuscript_pgrv2.sh aggregate``.
"""
from __future__ import annotations

import argparse
import os
from pathlib import Path

os.environ.setdefault("MPLCONFIGDIR", str(Path(".cache/matplotlib").resolve()))
Path(os.environ["MPLCONFIGDIR"]).mkdir(parents=True, exist_ok=True)
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from source.plot.manuscript_style import (
    AXIS_FONT_SIZE, BAR_VALUE_FONT_SIZE, FIGURE_WIDTH, FONT_FAMILY,
    LEGEND_FONT_SIZE, PANEL_FONT_SIZE, TICK_FONT_SIZE,
)


METHODS = ("GADO", "Phen2Gene", "CADA", "PhenGeneRanker")
COLORS = {
    "GADO": "#929292",
    "Phen2Gene": "#2878B8",
    "CADA": "#EC8305",
    "PhenGeneRanker": "#CF173F",
}
FORMATS = ("pdf", "svg", "png", "eps")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--metrics",
        type=Path,
        default=Path(
            "results/release/PGRanker/benchmark_277/comparison/"
            "benchmark_277_performance_three_seed_numeric.tsv"
        ),
        help="Canonical three-seed method summary.",
    )
    parser.add_argument(
        "--per-case",
        type=Path,
        default=Path(
            "results/release/PGRanker/benchmark_277/comparison/"
            "per_case_metrics_by_seed.tsv"
        ),
        help="Per-case metrics containing fixed baselines and all PGRv2 seeds.",
    )
    parser.add_argument(
        "--out",
        type=Path,
        default=Path("plots/manuscript/PGRv2/benchmark_277"),
        help="Output directory.",
    )
    parser.add_argument(
        "--formats",
        default="svg,pdf,eps",
        help="Comma-separated figure formats (default: %(default)s).",
    )
    parser.add_argument("--dpi", type=int, default=300)
    return parser.parse_args()


def requested_formats(value: str) -> list[str]:
    formats = [item.strip().lower() for item in value.split(",") if item.strip()]
    unsupported = sorted(set(formats) - set(FORMATS))
    if unsupported:
        raise ValueError(f"Unsupported formats: {unsupported}; choose from {FORMATS}")
    if not formats:
        raise ValueError("At least one output format is required")
    return list(dict.fromkeys(formats))


def save_figure(fig, stem: Path, formats: list[str], dpi: int) -> None:
    stem.parent.mkdir(parents=True, exist_ok=True)
    for extension in formats:
        kwargs = {"bbox_inches": fig.bbox_inches}
        if extension == "png":
            kwargs["dpi"] = dpi
        fig.savefig(stem.with_suffix(f".{extension}"), **kwargs)


def validate_methods(frame: pd.DataFrame, label: str) -> None:
    present = set(frame["method"].astype(str))
    missing = set(METHODS) - present
    if missing:
        raise ValueError(f"{label} lacks methods: {sorted(missing)}")


def recall_values(per_case: pd.DataFrame) -> pd.DataFrame:
    required = {"method", "model_seed", "case_id"}
    required |= {f"hit_at_{k}" for k in range(1, 101)}
    missing = sorted(required - set(per_case.columns))
    if missing:
        raise ValueError(f"Per-case input lacks {len(missing)} columns: {missing}")
    validate_methods(per_case, "Per-case input")

    records: list[dict] = []
    for (method, model_seed), group in per_case.groupby(
        ["method", "model_seed"], sort=False, dropna=False
    ):
        if group["case_id"].astype(str).nunique() != 277:
            raise ValueError(
                f"Expected 277 cases for {method}/{model_seed}; found {len(group)}"
            )
        for k in range(1, 101):
            values = pd.to_numeric(group[f"hit_at_{k}"], errors="raise")
            records.append(
                {
                    "method": method,
                    "model_seed": model_seed,
                    "k": k,
                    "recall": float(values.mean()),
                }
            )
    by_seed = pd.DataFrame(records)
    return (
        by_seed.groupby(["method", "k"], as_index=False)
        .agg(recall_mean=("recall", "mean"), recall_std=("recall", "std"))
        .fillna({"recall_std": 0.0})
    )


def draw_combined(
    metrics: pd.DataFrame, values: pd.DataFrame,
    output: Path, formats: list[str], dpi: int,
) -> None:
    """Full-width Recall@1..100 curve above MRR and median-rank bars."""
    required = {"method", "mrr_mean", "median_rank_fixed_mean"}
    missing = sorted(required - set(metrics.columns))
    if missing:
        raise ValueError(f"Metrics input lacks columns: {missing}")
    validate_methods(metrics, "Metrics input")
    validate_methods(values, "Recall values")
    table = metrics.set_index("method").loc[list(METHODS)]
    labels = ["PGRanker" if method == "PhenGeneRanker" else method for method in METHODS]
    colors = [COLORS[method] for method in METHODS]

    # Match the manuscript's serif typography and bold annotations. Explicit
    # margins keep automatic layout from opening a large gap between (a)/(b).
    plt.rcParams["font.family"] = FONT_FAMILY
    # Keep the recall panel 50% taller than the bar panels.
    fig = plt.figure(figsize=(FIGURE_WIDTH, 8.5))
    grid = fig.add_gridspec(
        2, 2, height_ratios=(1.5, 1), left=0.10, right=0.985,
        bottom=0.13, top=0.93, hspace=0.416, wspace=0.30,
    )
    mrr_ax = fig.add_subplot(grid[1, 0])
    median_ax = fig.add_subplot(grid[1, 1])
    recall_ax = fig.add_subplot(grid[0, :])
    x = np.arange(len(METHODS))

    for ax, column, ylabel, ylim, ticks, fmt in (
        (mrr_ax, "mrr_mean", "Mean reciprocal rank", (0, 0.23),
         np.arange(0, 0.201, 0.05), ".3f"),
        (median_ax, "median_rank_fixed_mean", "Median causal-gene rank", (0, 720),
         np.arange(0, 601, 200), ".0f"),
    ):
        means = table[column].to_numpy(float)
        ax.bar(x, means, width=0.56, color=colors, edgecolor="none")
        for position, mean in zip(x, means):
            ax.annotate(format(mean, fmt), (position, mean),
                        xytext=(0, 5), textcoords="offset points",
                        ha="center", va="bottom", fontsize=BAR_VALUE_FONT_SIZE, fontweight="bold")
        ax.set_xticks(x, labels)
        ax.set_ylabel(ylabel, fontsize=AXIS_FONT_SIZE, labelpad=10)
        ax.set_ylim(*ylim)
        ax.set_yticks(ticks)
        # Use the available panel width so full-size method labels do not touch.
        ax.margins(x=0.03)

    for method, label in zip(METHODS, labels):
        frame = values.loc[values["method"].eq(method)].sort_values("k")
        if frame["k"].tolist() != list(range(1, 101)):
            raise ValueError(f"{method} lacks the complete Recall@1..100 grid")
        recall_ax.step(
            frame["k"].to_numpy(float), 100 * frame["recall_mean"].to_numpy(float),
            where="post", color=COLORS[method], label=label,
            linewidth=2.4 if method == "PhenGeneRanker" else 1.9,
        )
    recall_ax.set_xlim(1, 100)
    recall_ax.set_ylim(0, 60)
    recall_ax.set_xticks([1, 20, 40, 60, 80, 100])
    recall_ax.set_yticks(np.arange(0, 61, 10))
    recall_ax.set_xlabel("Rank cutoff k", fontsize=AXIS_FONT_SIZE, labelpad=8)
    recall_ax.set_ylabel("Recall@k (%)", fontsize=AXIS_FONT_SIZE, labelpad=10)
    handles, legend_labels = recall_ax.get_legend_handles_labels()
    fig.legend(handles[::-1], legend_labels[::-1], loc="lower center",
               bbox_to_anchor=(0.54, 0.02), ncol=4, frameon=False, fontsize=LEGEND_FONT_SIZE,
               handlelength=2.5, columnspacing=2.0)

    for ax, panel in zip((recall_ax, mrr_ax, median_ax), ("a", "b", "c")):
        ax.text(0, 1.05, f"({panel})", transform=ax.transAxes,
                ha="left", va="bottom", fontsize=PANEL_FONT_SIZE, fontweight="bold")
        ax.tick_params(axis="both", labelsize=TICK_FONT_SIZE, pad=5)
        ax.spines[["top", "right"]].set_visible(False)
        ax.set_axisbelow(True)
        ax.grid(axis="y", color="#dddddd", linestyle="--", linewidth=0.5)
    save_figure(fig, output / "benchmark_277_combined", formats, dpi)
    plt.close(fig)
    table.reset_index().to_csv(output / "benchmark_277_mrr_values.tsv", sep="\t", index=False)
    values.to_csv(output / "benchmark_277_recall_at_k_values.tsv", sep="\t", index=False)


def main() -> None:
    args = parse_args()
    formats = requested_formats(args.formats)
    if args.dpi <= 0:
        raise ValueError("--dpi must be positive")
    if not args.metrics.is_file():
        raise FileNotFoundError(args.metrics)
    if not args.per_case.is_file():
        raise FileNotFoundError(args.per_case)
    args.out.mkdir(parents=True, exist_ok=True)
    metrics = pd.read_csv(args.metrics, sep="\t")
    per_case = pd.read_csv(
        args.per_case, sep="\t", dtype={"case_id": str, "model_seed": str}
    )
    values = recall_values(per_case)
    draw_combined(metrics, values, args.out, formats, args.dpi)
    print(
        f"Wrote combined Benchmark-277 manuscript figure in {', '.join(formats)} "
        f"to {args.out.resolve()}"
    )


if __name__ == "__main__":
    main()
