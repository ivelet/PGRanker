#!/usr/bin/env python3
"""Create publication figures for the controlled HPO perturbation experiment.

The main figure combines the manuscript's four exact, unfitted Recall@10
trajectories (a-d) with its grouped absolute trajectory AUC chart (e).
Every plotted trajectory and case-level AUC is exported as a TSV file.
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
    AXIS_FONT_SIZE, FIGURE_WIDTH, FONT_FAMILY,
    LEGEND_FONT_SIZE, PANEL_FONT_SIZE, TICK_FONT_SIZE,
)


METHODS = ("PhenGeneRanker", "CADA", "Phen2Gene", "GADO")
BASELINES = ("CADA", "Phen2Gene", "GADO")
PANELS = (
    ("dropout", "removal", "Missing phenotype terms", "HPO terms removed (%)"),
    ("noise", "addition", "Added incorrect terms", "Incorrect terms added (%)"),
    ("noise", "substitution", "Substituted incorrect terms", "HPO terms substituted (%)"),
    ("ancestor", "coarsening", "Less-specific phenotype terms\N{DAGGER}", "Ancestor steps"),
)
COLORS = {
    "PhenGeneRanker": "#D55E00",
    "CADA": "#0072B2",
    "Phen2Gene": "#009E73",
    "GADO": "#7A5195",
}
MARKERS = {"PhenGeneRanker": "o", "CADA": "s", "Phen2Gene": "^", "GADO": "D"}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--summary", type=Path, required=True)
    parser.add_argument("--per-case", type=Path, required=True)
    parser.add_argument("--resilience", type=Path)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--formats", default="pdf,svg,png,eps")
    parser.add_argument("--dpi", type=int, default=300)
    parser.add_argument("--main-only", action="store_true",
                        help="Compatibility flag; the released workflow generates only the combined manuscript figure.")
    return parser.parse_args()


def validate_inputs(summary: pd.DataFrame, per_case: pd.DataFrame) -> None:
    summary_required = {
        "method", "experiment", "arm", "condition", "severity",
        "mean_actual_severity", "recall_at_10", "mrr", "n_cases",
    }
    case_required = {
        "method", "experiment", "arm", "condition", "severity",
        "source_case_id", "hit_at_10", "reciprocal_rank",
    }
    if missing := summary_required - set(summary):
        raise ValueError(f"summary lacks columns: {sorted(missing)}")
    if missing := case_required - set(per_case):
        raise ValueError(f"per-case table lacks columns: {sorted(missing)}")
    expected_panels = {(experiment, arm) for experiment, arm, _, _ in PANELS}
    if set(zip(summary.experiment, summary.arm)) != expected_panels:
        raise ValueError("summary does not contain exactly the four expected perturbation arms")
    if set(summary.method) != set(METHODS):
        raise ValueError(f"summary methods differ from expected methods: {sorted(set(summary.method))}")
    duplicates = per_case.duplicated(
        ["method", "experiment", "arm", "condition", "source_case_id"]
    )
    if duplicates.any():
        raise ValueError("per-case table contains duplicate method-condition-case rows")
    for experiment, arm, _, _ in PANELS:
        subset = per_case[(per_case.experiment == experiment) & (per_case.arm == arm)]
        reference_cases: set[str] | None = None
        for method in METHODS:
            method_rows = subset[subset.method == method]
            cases = set(method_rows.source_case_id.astype(str))
            if reference_cases is None:
                reference_cases = cases
            elif cases != reference_cases:
                raise ValueError(f"case denominator differs for {experiment}/{arm}/{method}")
            counts = method_rows.groupby("source_case_id").severity.nunique()
            if len(counts) == 0 or counts.nunique() != 1 or counts.iloc[0] != 4:
                raise ValueError(f"expected four conditions per case for {experiment}/{arm}/{method}")


def trajectory_data(summary: pd.DataFrame) -> pd.DataFrame:
    records = []
    for panel_order, (experiment, arm, title, xlabel) in enumerate(PANELS):
        panel = summary[(summary.experiment == experiment) & (summary.arm == arm)]
        for row in panel.to_dict("records"):
            plot_x = row["severity"] if experiment == "ancestor" else 100 * row["mean_actual_severity"]
            records.append({
                "method": row["method"],
                "experiment": row["experiment"],
                "arm": row["arm"],
                "condition": row["condition"],
                "severity": row["severity"],
                "mean_actual_severity": row["mean_actual_severity"],
                "n_cases": row["n_cases"],
                "n_perturbation_repeats": row.get("n_perturbation_repeats", ""),
                "ranked_fraction": row.get("ranked_fraction", ""),
                "recall_at_10": row["recall_at_10"],
                "mrr": row["mrr"],
                "panel_order": panel_order,
                "panel_title": title,
                "x_label": xlabel,
                "plot_x": plot_x,
                "recall_at_10_percent": 100 * row["recall_at_10"],
            })
    return pd.DataFrame(records).sort_values(["panel_order", "method", "severity"])


def calculate_case_auc(per_case: pd.DataFrame) -> pd.DataFrame:
    records = []
    integrate = np.trapezoid if hasattr(np, "trapezoid") else np.trapz
    keys = ["method", "experiment", "arm", "source_case_id"]
    for (method, experiment, arm, case_id), values in per_case.groupby(keys, sort=True):
        values = values.sort_values("severity")
        x = values.severity.to_numpy(float)
        if len(x) != 4 or x[-1] <= x[0]:
            raise ValueError(f"invalid severity trajectory for {method}/{experiment}/{arm}/{case_id}")
        x = (x - x[0]) / (x[-1] - x[0])
        records.append({
            "method": method,
            "experiment": experiment,
            "arm": arm,
            "source_case_id": str(case_id),
            "recall_at_10_auc": float(integrate(values.hit_at_10.to_numpy(float), x)),
            "mrr_auc": float(integrate(values.reciprocal_rank.to_numpy(float), x)),
        })
    return pd.DataFrame(records)


def validate_auc(case_auc: pd.DataFrame, resilience_path: Path | None) -> None:
    if resilience_path is None:
        return
    expected = pd.read_csv(resilience_path, sep="\t")
    observed = (
        case_auc.groupby(["method", "experiment", "arm"], as_index=False)
        .agg(recall_at_10_auc=("recall_at_10_auc", "mean"), mrr_auc=("mrr_auc", "mean"))
    )
    merged = expected.merge(
        observed, on=["method", "experiment", "arm"], suffixes=("_expected", "_observed"),
        validate="one_to_one",
    )
    if len(merged) != len(observed):
        raise ValueError("resilience table does not contain all case-level AUC groups")
    for metric in ("recall_at_10_auc", "mrr_auc"):
        if not np.allclose(merged[f"{metric}_expected"], merged[f"{metric}_observed"], atol=1e-12):
            raise ValueError(f"recomputed {metric} does not match resilience summary")








def draw_main(
    trajectory: pd.DataFrame,
    comparisons: pd.DataFrame,
    output: Path,
    formats: list[str],
    dpi: int,
) -> None:
    # Match the manuscript figures: serif type, original method colors/markers,
    # four unadorned trajectories above the full-width grouped AUC chart.
    manuscript_colors = {
        "PhenGeneRanker": "#CF173F", "CADA": "#EC8305",
        "Phen2Gene": "#2878B8", "GADO": "#929292",
    }
    display = {method: "PGRanker" if method == "PhenGeneRanker" else method for method in METHODS}
    xlabels = ("Terms removed (%)", "Incorrect terms added (%)",
               "Terms substituted (%)", "Ancestor steps")
    with plt.rc_context({"font.family": FONT_FAMILY}):
        fig = plt.figure(figsize=(FIGURE_WIDTH, 7.0))
        grid = fig.add_gridspec(
            2, 4, height_ratios=(1, 1.5), left=0.085, right=0.985,
            bottom=0.12, top=0.86, hspace=0.72, wspace=0.30,
        )
        axes = [fig.add_subplot(grid[0, index]) for index in range(4)]
        auc_axis = fig.add_subplot(grid[1, :])
        for index, (axis, (experiment, arm, _, _)) in enumerate(zip(axes, PANELS)):
            panel = trajectory[(trajectory.experiment == experiment) & (trajectory.arm == arm)]
            for method in METHODS:
                rows = panel[panel.method == method].sort_values("severity")
                axis.plot(rows.plot_x, rows.recall_at_10_percent,
                          color=manuscript_colors[method], marker=MARKERS[method],
                          markersize=3.0, linewidth=1.6, markeredgewidth=0.5,
                          label=display[method])
            ticks = sorted(panel.plot_x.unique())
            axis.set_xticks(ticks)
            axis.set_xticklabels([str(int(round(value))) for value in ticks])
            axis.set_xlabel(xlabels[index], fontsize=AXIS_FONT_SIZE, labelpad=6)
            axis.set_ylim(0, 35)
            axis.set_yticks([0, 10, 20, 30])
            if index == 0:
                axis.set_ylabel("Recall@10 (%)", fontsize=AXIS_FONT_SIZE, labelpad=8)
            else:
                axis.tick_params(labelleft=False)
            axis.text(0, 1.08, f"({chr(ord('a') + index)})", transform=axis.transAxes,
                      fontsize=PANEL_FONT_SIZE, fontweight="bold", ha="left", va="bottom")
        handles, labels = axes[0].get_legend_handles_labels()
        fig.legend(handles, labels, loc="upper center", bbox_to_anchor=(0.54, 1.0),
                   ncol=4, frameon=False, fontsize=LEGEND_FONT_SIZE, handlelength=2.2, columnspacing=1.8)

        recall = comparisons[comparisons.metric == "recall_at_10_auc"]
        auc_records = []
        for panel_order, (experiment, arm, _, _) in enumerate(PANELS):
            panel = recall[(recall.experiment == experiment) & (recall.arm == arm)].set_index("baseline")
            auc_records.append({"panel_order": panel_order, "method": "PhenGeneRanker",
                                "auc_percent": 100 * panel.mean_auc_pgr.iloc[0]})
            for baseline in BASELINES:
                auc_records.append({"panel_order": panel_order, "method": baseline,
                                    "auc_percent": 100 * panel.loc[baseline, "mean_auc_baseline"]})
        auc = pd.DataFrame(auc_records)
        centers = np.arange(4, dtype=float)
        width = 0.16
        bar_methods = tuple(reversed(METHODS))
        for method, offset in zip(bar_methods, np.array([-1.5, -0.5, 0.5, 1.5]) * width):
            rows = auc[auc.method == method].sort_values("panel_order")
            auc_axis.bar(centers + offset, rows.auc_percent, width=width * 0.94,
                         color=manuscript_colors[method], edgecolor="none", label=display[method])
        auc_axis.set_xticks(centers, ["Removal", "Addition", "Substitution", "Ancestor replacement"])
        auc_axis.set_ylim(0, 32)
        auc_axis.set_yticks([0, 10, 20, 30])
        auc_axis.set_ylabel("Recall@10 AUC (%)", fontsize=AXIS_FONT_SIZE, labelpad=8)
        auc_axis.text(0, 1.08, "(e)", transform=auc_axis.transAxes,
                      fontsize=PANEL_FONT_SIZE, fontweight="bold", ha="left", va="bottom")
        auc_axis.legend(loc="lower center", bbox_to_anchor=(0.54, 1.10), ncol=4,
                        frameon=False, fontsize=LEGEND_FONT_SIZE, handlelength=2.2, columnspacing=1.8)
        for axis in [*axes, auc_axis]:
            axis.spines[["top", "right"]].set_visible(False)
            axis.tick_params(labelsize=TICK_FONT_SIZE, width=0.8, length=4, pad=4)
            axis.set_axisbelow(True)
            axis.grid(axis="y", color="#dddddd", linestyle="--", linewidth=0.5)
        for extension in formats:
            fig.savefig(output.with_suffix(f".{extension}"), dpi=dpi, bbox_inches=fig.bbox_inches)
        plt.close(fig)









def auc_comparisons(case_auc):
    """Arrange absolute mean AUC values for the manuscript's grouped bars."""
    means=case_auc.groupby(['method','experiment','arm'],as_index=False)[['recall_at_10_auc','mrr_auc']].mean()
    rows=[]
    for (experiment,arm),group in means.groupby(['experiment','arm']):
        group=group.set_index('method')
        for baseline in BASELINES:
            rows.append({'metric':'recall_at_10_auc','experiment':experiment,'arm':arm,
                'baseline':baseline,'mean_auc_pgr':group.loc['PhenGeneRanker','recall_at_10_auc'],
                'mean_auc_baseline':group.loc[baseline,'recall_at_10_auc']})
    return pd.DataFrame(rows)


def main():
    args=parse_args()
    summary=pd.read_csv(args.summary,sep='\t');per_case=pd.read_csv(args.per_case,sep='\t')
    validate_inputs(summary,per_case)
    trajectory=trajectory_data(summary);auc=calculate_case_auc(per_case)
    validate_auc(auc,args.resilience)
    args.out.mkdir(parents=True,exist_ok=True)
    trajectory.to_csv(args.out/'phenotype_perturbation_trajectory_values.tsv',sep='\t',index=False)
    auc.to_csv(args.out/'phenotype_perturbation_case_auc.tsv',sep='\t',index=False)
    formats=[x.strip() for x in args.formats.split(',') if x.strip()]
    if not formats or set(formats)-{'svg','pdf','eps','png'}:raise ValueError('Choose svg,pdf,eps,png formats')
    draw_main(trajectory,auc_comparisons(auc),args.out/'phenotype_perturbation_main',formats,args.dpi)
    (args.out/'phenotype_perturbation_main_caption.txt').write_text(
        'Figure 3. Robustness to phenotype degradation on Benchmark-277. '
        '(a-d) Recall@10 across term removal, addition, substitution and ancestor replacement. '
        '(e) Absolute Recall@10 AUC over normalized tested severity. '
        'The 231 eligible cases are retained in the denominator, including ontology-incompatible queries.\n')
    print(f'Figure 3 and supporting numerical data: {args.out}')

if __name__=='__main__':main()
