#!/usr/bin/env python3
"""Draw the canonical PGRv2 lookup-seeded GeneNet architecture."""

from __future__ import annotations

import argparse
import os
from pathlib import Path

os.environ.setdefault("MPLCONFIGDIR", str(Path(".cache/matplotlib").resolve()))

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Circle, FancyArrowPatch, FancyBboxPatch


FORMATS = ("pdf", "svg", "png", "eps")
INK = "#1F2937"
MUTED = "#52606D"
LOOKUP = "#E8F2FF"
LOOKUP_EDGE = "#2563A6"
GRAPH = "#EAF8EF"
GRAPH_EDGE = "#23864A"
PROFILE = "#FFF2DF"
PROFILE_EDGE = "#C96A12"
SCORER = "#F4ECFF"
SCORER_EDGE = "#7745A8"
NOTE = "#FFF9D8"
NOTE_EDGE = "#B68B00"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--out",
        type=Path,
        default=Path("plots/manuscript/PGRv2/method/pgrv2_corrected_architecture"),
    )
    parser.add_argument("--dpi", type=int, default=300)
    return parser.parse_args()


def box(
    ax,
    x: float,
    y: float,
    w: float,
    h: float,
    title: str,
    detail: str = "",
    *,
    face: str = "white",
    edge: str = INK,
    title_size: float = 10.5,
    detail_size: float = 8.2,
    linewidth: float = 1.5,
):
    patch = FancyBboxPatch(
        (x, y),
        w,
        h,
        boxstyle="round,pad=0.025,rounding_size=0.08",
        facecolor=face,
        edgecolor=edge,
        linewidth=linewidth,
        zorder=3,
    )
    ax.add_patch(patch)
    center_x = x + w / 2
    if detail:
        ax.text(
            center_x,
            y + h * 0.64,
            title,
            ha="center",
            va="center",
            fontsize=title_size,
            fontweight="bold",
            color=INK,
            zorder=4,
        )
        ax.text(
            center_x,
            y + h * 0.30,
            detail,
            ha="center",
            va="center",
            fontsize=detail_size,
            color=MUTED,
            linespacing=1.25,
            zorder=4,
        )
    else:
        ax.text(
            center_x,
            y + h / 2,
            title,
            ha="center",
            va="center",
            fontsize=title_size,
            fontweight="bold",
            color=INK,
            zorder=4,
        )
    return patch


def arrow(
    ax,
    start: tuple[float, float],
    end: tuple[float, float],
    *,
    color: str = INK,
    label: str | None = None,
    label_offset: tuple[float, float] = (0, 0.15),
    connectionstyle: str = "arc3",
    linewidth: float = 1.7,
):
    patch = FancyArrowPatch(
        start,
        end,
        arrowstyle="-|>",
        mutation_scale=13,
        linewidth=linewidth,
        color=color,
        connectionstyle=connectionstyle,
        shrinkA=2,
        shrinkB=2,
        zorder=2,
    )
    ax.add_patch(patch)
    if label:
        x = (start[0] + end[0]) / 2 + label_offset[0]
        y = (start[1] + end[1]) / 2 + label_offset[1]
        ax.text(x, y, label, ha="center", va="center", fontsize=8, color=MUTED)
    return patch


def draw_self_loop_inset(ax, x: float, y: float) -> None:
    center = (x + 0.65, y + 0.58)
    neighbors = [(x + 0.12, y + 0.22), (x + 0.12, y + 0.92), (x + 1.18, y + 0.20)]
    for node in neighbors:
        arrow(ax, node, center, color=GRAPH_EDGE, linewidth=1.15)
        ax.add_patch(Circle(node, 0.075, facecolor="white", edgecolor=GRAPH_EDGE, lw=1.2, zorder=4))
    ax.add_patch(Circle(center, 0.105, facecolor=GRAPH_EDGE, edgecolor=GRAPH_EDGE, lw=1.2, zorder=5))
    loop = FancyArrowPatch(
        (center[0] - 0.055, center[1] + 0.09),
        (center[0] + 0.075, center[1] + 0.075),
        connectionstyle="arc3,rad=-2.0",
        arrowstyle="-|>",
        mutation_scale=10,
        lw=1.6,
        color="#B42318",
        zorder=6,
    )
    ax.add_patch(loop)
    ax.text(center[0], y + 1.20, "self-edge  $i\\to i$", ha="center", fontsize=7.8, color="#B42318", fontweight="bold")


def draw() -> plt.Figure:
    fig, ax = plt.subplots(figsize=(16, 10))
    ax.set_xlim(0, 16)
    ax.set_ylim(0, 10)
    ax.axis("off")

    ax.text(
        0.55,
        9.62,
        "PGRanker: lookup-seeded graph ranking",
        fontsize=20,
        fontweight="bold",
        color=INK,
        ha="left",
    )
    ax.text(
        0.57,
        9.24,
        "Direct phenotype support is the patient-specific graph input; it is not added again as a separate final score.",
        fontsize=10.5,
        color=MUTED,
        ha="left",
    )

    # Input and the two patient-dependent branches.
    box(
        ax,
        0.55,
        6.68,
        1.85,
        1.15,
        "Patient HPO terms",
        "$P=\\{t_1,\\ldots,t_m\\}$",
        face="#F6F8FA",
        edge=INK,
    )
    box(
        ax,
        3.00,
        7.34,
        2.25,
        1.18,
        "Direct HPO-gene lookup",
        "mean binary support over valid HPO terms",
        face=LOOKUP,
        edge=LOOKUP_EDGE,
    )
    box(
        ax,
        5.84,
        7.34,
        1.62,
        1.18,
        "Support vector",
        "$s\\in\\mathbb{R}^{21,592}$\none scalar per gene",
        face=LOOKUP,
        edge=LOOKUP_EDGE,
    )
    box(
        ax,
        8.02,
        7.34,
        1.82,
        1.18,
        "Node projection",
        "Linear $1\\to256$\n+ LeakyReLU",
        face=GRAPH,
        edge=GRAPH_EDGE,
    )
    box(
        ax,
        10.47,
        6.91,
        3.18,
        1.82,
        "One residual weighted GATConv",
        "4 heads averaged; HumanNet confidence in attention\nSELF-LOOPS INCLUDED; LeakyReLU + residual + LayerNorm",
        face=GRAPH,
        edge=GRAPH_EDGE,
        title_size=10.4,
        detail_size=7.9,
    )
    box(
        ax,
        14.12,
        7.34,
        1.34,
        1.18,
        "Gene vector",
        "$\\mathbf{g}'_i\\in\\mathbb{R}^{256}$",
        face=GRAPH,
        edge=GRAPH_EDGE,
    )

    arrow(ax, (2.40, 7.45), (3.00, 7.91), color=LOOKUP_EDGE)
    arrow(ax, (5.25, 7.93), (5.84, 7.93), color=LOOKUP_EDGE)
    arrow(ax, (7.46, 7.93), (8.02, 7.93), color=GRAPH_EDGE)
    arrow(ax, (9.84, 7.93), (10.47, 7.93), color=GRAPH_EDGE)
    arrow(ax, (13.65, 7.93), (14.12, 7.93), color=GRAPH_EDGE)

    box(
        ax,
        3.00,
        5.16,
        2.25,
        1.16,
        "HPO attention encoder",
        "learned HPO embeddings\nattention-weighted pooling",
        face=PROFILE,
        edge=PROFILE_EDGE,
    )
    box(
        ax,
        5.84,
        5.16,
        1.62,
        1.16,
        "Patient vector",
        "$\\mathbf{q}\\in\\mathbb{R}^{256}$",
        face=PROFILE,
        edge=PROFILE_EDGE,
    )
    arrow(ax, (2.40, 7.04), (3.00, 5.75), color=PROFILE_EDGE, connectionstyle="arc3,rad=0.12")
    arrow(ax, (5.25, 5.74), (5.84, 5.74), color=PROFILE_EDGE)

    # Small explicit neighborhood inset.
    ax.add_patch(
        FancyBboxPatch(
            (11.36, 8.84),
            1.40,
            0.62,
            boxstyle="round,pad=0.02,rounding_size=0.06",
            facecolor=NOTE,
            edgecolor=NOTE_EDGE,
            linewidth=1.15,
            zorder=2,
        )
    )
    ax.text(12.06, 9.15, "Neighborhood is $\\mathcal{N}(i)\\cup\\{i\\}$", ha="center", va="center", fontsize=7.7, color=INK)
    draw_self_loop_inset(ax, 9.72, 8.74)
    arrow(ax, (10.98, 9.12), (11.36, 9.12), color="#B42318", linewidth=1.1)

    # Exact graph scorer.
    ax.text(0.57, 4.58, "Candidate-gene scorer", fontsize=14.5, fontweight="bold", color=INK)
    ax.text(
        0.57,
        4.28,
        "For every candidate gene $i$, construct four 256-dimensional blocks and concatenate them.",
        fontsize=9.5,
        color=MUTED,
    )

    feature_specs = (
        (0.62, "$\\mathbf{g}'_i$", "graph-updated gene\n256 dimensions", GRAPH, GRAPH_EDGE),
        (3.04, "$\\mathbf{q}$", "patient profile\n256 dimensions", PROFILE, PROFILE_EDGE),
        (5.46, "$\\mathbf{g}'_i\\odot\\mathbf{q}$", "element-wise product\n256 dimensions", SCORER, SCORER_EDGE),
        (7.88, "$|\\mathbf{g}'_i-\\mathbf{q}|$", "absolute difference\n256 dimensions", SCORER, SCORER_EDGE),
    )
    for x, title, detail, face, edge in feature_specs:
        box(ax, x, 2.70, 1.95, 1.16, title, detail, face=face, edge=edge, title_size=12.0)

    box(
        ax,
        10.56,
        2.70,
        1.58,
        1.16,
        "CONCAT",
        "$\\mathbf{r}_i\\in\\mathbb{R}^{1024}$",
        face=SCORER,
        edge=SCORER_EDGE,
        title_size=11.5,
    )
    for x in (2.57, 4.99, 7.41, 9.83):
        arrow(ax, (x, 3.28), (10.56, 3.28), color=SCORER_EDGE, connectionstyle="arc3,rad=0.0", linewidth=1.3)

    box(
        ax,
        12.67,
        2.55,
        1.72,
        1.46,
        "Graph-scoring MLP",
        "1024 $\\to$ 512 $\\to$ 256 $\\to$ 1\nLeakyReLU + dropout",
        face=SCORER,
        edge=SCORER_EDGE,
    )
    box(
        ax,
        14.82,
        2.70,
        0.76,
        1.16,
        "Score",
        "$y_i$",
        face="#F6F8FA",
        edge=INK,
        title_size=10.5,
    )
    arrow(ax, (12.14, 3.28), (12.67, 3.28), color=SCORER_EDGE)
    arrow(ax, (14.39, 3.28), (14.82, 3.28), color=INK)

    # Route the two actual representations into the scorer blocks.
    arrow(
        ax,
        (14.79, 7.34),
        (1.60, 3.86),
        color=GRAPH_EDGE,
        connectionstyle="arc3,rad=0.18",
        label="same $\\mathbf{g}'_i$ is used in three scorer blocks",
        label_offset=(1.1, -0.15),
        linewidth=1.35,
    )
    arrow(
        ax,
        (6.65, 5.16),
        (4.02, 3.86),
        color=PROFILE_EDGE,
        connectionstyle="arc3,rad=-0.08",
        label="same $\\mathbf{q}$ is used in three scorer blocks",
        label_offset=(-0.35, 0.03),
        linewidth=1.35,
    )

    box(
        ax,
        0.62,
        0.62,
        14.96,
        1.18,
        "Canonical PGRv2 prediction rule",
        "Rank all 21,592 genes by the ungated graph-head score $y_i$.  No direct lookup score and no adaptive gate are added at inference.  "
        "The lookup has already been integrated by seeding the graph.",
        face=NOTE,
        edge=NOTE_EDGE,
        title_size=11.4,
        detail_size=9.2,
    )

    fig.subplots_adjust(left=0.015, right=0.985, bottom=0.02, top=0.985)
    return fig


def main() -> None:
    args = parse_args()
    args.out.parent.mkdir(parents=True, exist_ok=True)
    figure = draw()
    for extension in FORMATS:
        options = {"bbox_inches": "tight"}
        if extension == "png":
            options["dpi"] = args.dpi
        figure.savefig(args.out.with_suffix(f".{extension}"), **options)
    plt.close(figure)
    print(f"Wrote corrected PGRv2 architecture figure to {args.out} in {', '.join(FORMATS)}")


if __name__ == "__main__":
    main()
