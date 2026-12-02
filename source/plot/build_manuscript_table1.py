"""Rebuild PGRv2 manuscript Table 1 from frozen seed-level predictions."""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import wilcoxon

from source.benchmark.comparison import holm as holm_adjust

SEEDS = (42, 43, 44)
METHODS = ("GADO", "Phen2Gene", "CADA", "PGRanker")
KS = (1, 5, 10, 20, 50, 100)
METRICS = ("MRR", *(f"Recall@{k}" for k in KS))


def validate_predictions(frame: pd.DataFrame, rank_column: str) -> pd.DataFrame:
    """Keep misses, reject inconsistent saved metrics, and freeze case order."""
    if frame.case_id.isna().any() or frame.case_id.duplicated().any():
        raise ValueError("Missing or duplicate case IDs")
    frame = frame.set_index("case_id").sort_index()
    ranks = pd.to_numeric(frame[rank_column], errors="raise")
    valid = ranks.dropna()
    # External methods may return a larger gene universe than PGR's 21,592.
    if not ((valid >= 1) & np.isfinite(valid) & (valid == np.floor(valid))).all():
        raise ValueError("Invalid causal-gene ranks")
    expected_rr = (1 / ranks).fillna(0)
    if not np.allclose(frame.reciprocal_rank, expected_rr, rtol=0, atol=1e-12):
        raise ValueError("Reciprocal ranks disagree with saved ranks")
    for k in KS:
        if not np.array_equal(frame[f"hit_at_{k}"], ranks.le(k).astype(int)):
            raise ValueError(f"Recall@{k} disagrees with saved ranks")
    return frame.rename(columns={rank_column: "rank"})


def summarize(frames: list[pd.DataFrame]) -> tuple[dict, np.ndarray]:
    """Average seed metrics; never take the median of case-averaged ranks."""
    reference = frames[0].index
    if any(not f.index.equals(reference) for f in frames):
        raise ValueError("Predictions must have identical case sets")
    values = np.stack([
        f[["reciprocal_rank", *(f"hit_at_{k}" for k in KS)]].to_numpy(float)
        for f in frames
    ])
    case_means = values.mean(axis=0)
    row = dict(zip(METRICS, case_means.mean(axis=0)))
    row["Median rank"] = float(np.mean([f["rank"].fillna(21593).median() for f in frames]))
    return row, case_means


def percentile_intervals(case_values: np.ndarray, resamples=2000, seed=42):
    if resamples <= 0:
        raise ValueError("Bootstrap resample count must be positive")
    indices = np.random.default_rng(seed).integers(
        0, len(case_values), size=(resamples, len(case_values))
    )
    return np.quantile(case_values[indices].mean(axis=1), [.025, .975], axis=0)


def p_latex(value):
    mantissa, exponent = f"{value:.2e}".split("e")
    return rf"${mantissa} \times 10^{{{int(exponent)}}}$"


def build(benchmark_root: Path, baselines_path: Path, out: Path, resamples=2000, seed=42):
    source_paths = [benchmark_root / f"seed_{s}/per_case_results.tsv" for s in SEEDS]
    sources = [pd.read_csv(p, sep="\t", dtype={"case_id": str}) for p in source_paths]
    pgr = [validate_predictions(f, "causal_gene_rank") for f in sources]
    if any((f["rank"].dropna() > 21592).any() for f in pgr):
        raise ValueError("PGR rank exceeds the candidate universe")
    if len(pgr[0]) != 277:
        raise ValueError("Table 1 requires 277 cases")
    metrics, case_means = summarize(pgr)
    records = {"PGRanker": metrics}
    baseline_file = pd.read_csv(baselines_path, sep="\t", dtype={"case_id": str})
    p_values = []
    for method in METHODS[:-1]:
        b = validate_predictions(baseline_file[baseline_file.method.eq(method)], "causal_rank")
        if not b.index.equals(pgr[0].index):
            raise ValueError(f"Case set mismatch for {method}")
        records[method], b_values = summarize([b])
        delta = case_means[:, 0] - b_values[:, 0]
        p_values.append(1.0 if np.all(delta == 0) else float(wilcoxon(
            delta, alternative="greater", zero_method="pratt"
        ).pvalue))
    adjusted = dict(zip(METHODS[:-1], holm_adjust(p_values)))
    intervals = percentile_intervals(case_means, resamples, seed)
    ci = {name: (float(intervals[0, i]), float(intervals[1, i])) for i, name in enumerate(METRICS)}

    display_rows, latex_rows = [], []
    for name in (*METRICS, "Median rank"):
        percent = name.startswith("Recall")
        formatted = {}
        for method in METHODS:
            value = records[method][name]
            formatted[method] = f"{value:.0f}" if name == "Median rank" else (
                f"{100*value:.2f}%" if percent else f"{value:.4f}"
            )
        limits = "---" if name not in ci else (
            f"[{100*ci[name][0]:.2f}%, {100*ci[name][1]:.2f}%]" if percent
            else f"[{ci[name][0]:.4f}, {ci[name][1]:.4f}]"
        )
        display_rows.append({"Metric": name, **formatted, "PGR 95% CI": limits})
        cells = [formatted[m].replace("%", r"\%") for m in METHODS]
        cells[-1] = r"\textbf{" + cells[-1] + "}"
        latex_rows.append(" & ".join([name, *cells, limits.replace("%", r"\%")]) + r" \\")
    display_rows.append({"Metric": "PGR vs. method (adjusted p_Holm)",
                         **{m: f"{adjusted[m]:.2e}" for m in METHODS[:-1]},
                         "PGRanker": "---", "PGR 95% CI": "---"})
    latex_rows += [r"PGR vs.\ method \\",
                  "(one-sided Wilcoxon, adjusted $p_{\\mathrm{Holm}}$) & "
                  + " & ".join(p_latex(adjusted[m]) for m in METHODS[:-1]) + r" & --- & --- \\"]
    template = Path(__file__).with_name("templates") / "benchmark_277_table1.tex"
    latex = template.read_text().replace("@@ROWS@@", "\n\n".join(latex_rows))
    latex = latex.replace("@@RESAMPLES@@", f"{resamples:,}")
    out.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(display_rows).to_csv(out / "benchmark_277_performance_table.tsv", sep="\t", index=False)
    (out / "benchmark_277_performance_table.tex").write_text(latex)
    numeric = [{"metric": name, **{m: records[m][name] for m in METHODS},
                "pgr_ci_low": ci.get(name, (None, None))[0],
                "pgr_ci_high": ci.get(name, (None, None))[1]}
               for name in (*METRICS, "Median rank")]
    pd.DataFrame(numeric).to_csv(out / "benchmark_277_table1_numeric.tsv", sep="\t", index=False)
    metadata = {"model_seeds": SEEDS, "n_cases": 277, "unranked_sentinel": 21593,
                "aggregation": "mean of seed-level metrics, including seed-level medians",
                "bootstrap": {"resamples": resamples, "rng": "numpy.default_rng (PCG64)",
                              "seed": seed, "case_order": "case_id ascending (string)",
                              "sampling_unit": "case after seed averaging",
                              "interval": "pointwise percentile 2.5/97.5; numpy linear quantiles",
                              "scope": "PGRanker MRR and Recall@k only; no seed resampling"},
                "wilcoxon": {"alternative": "greater", "zero_method": "pratt", "method": "auto",
                             "p_holm": adjusted, "correction": "Holm across three baselines"},
                "versions": {"numpy": np.__version__, "pandas": pd.__version__},
                "source_sha256": {str(p): hashlib.sha256(p.read_bytes()).hexdigest()
                                  for p in [*source_paths, baselines_path]}}
    import scipy
    metadata["versions"]["scipy"] = scipy.__version__
    (out / "benchmark_277_table1_metadata.json").write_text(json.dumps(metadata, indent=2) + "\n")
    print(f"Wrote Table 1 TSV, LaTeX, numeric metrics and metadata to {out}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--benchmark-root", type=Path, default=Path("results/release/PGRanker/benchmark_277"))
    parser.add_argument("--baselines", type=Path, default=Path("data/release/baselines/benchmark_277.tsv"))
    parser.add_argument("--out", type=Path)
    parser.add_argument("--bootstrap-resamples", type=int, default=2000)
    parser.add_argument("--bootstrap-seed", type=int, default=42)
    args = parser.parse_args()
    build(args.benchmark_root, args.baselines, args.out or args.benchmark_root / "comparison",
          args.bootstrap_resamples, args.bootstrap_seed)


if __name__ == "__main__":
    main()
