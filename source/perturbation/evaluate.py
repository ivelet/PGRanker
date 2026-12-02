#!/usr/bin/env python3
"""Evaluate perturbation rankings with a fixed case denominator.

Rankings are canonical one-gene-symbol-per-line files under
``RANKINGS/METHOD/<percent-encoded query_id>.txt``.  A method can instead be
provided as ``METHOD=per_case_results.tsv`` via ``--method-metrics``; this is
useful for PhenGeneRanker's metrics-only inference.  Missing rows/files,
empty rankings, and absent causal genes are all retained as zero contributions.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from source.benchmark.comparison import AliasMap, filename, read_ranking
from source.evaluation_cutoffs import RECALL_KS

KS = RECALL_KS


def assignment(value: str) -> tuple[str, Path]:
    if "=" not in value:
        raise argparse.ArgumentTypeError("expected METHOD=PATH")
    method, path = value.split("=", 1)
    if not method or not path:
        raise argparse.ArgumentTypeError("expected METHOD=PATH")
    return method, Path(path)


def normalize_metric_file(path: Path) -> pd.DataFrame:
    data = pd.read_csv(path, sep="\t", dtype=str, keep_default_na=False)
    if "case_id" not in data:
        raise ValueError(f"{path} has no case_id column")
    rank_column = next((column for column in ("causal_rank", "causal_gene_rank")
                        if column in data), None)
    if rank_column is None:
        raise ValueError(f"{path} has no causal_rank or causal_gene_rank column")
    status_column = next((column for column in ("status", "evaluation_status")
                          if column in data), None)
    out = data[["case_id", rank_column]].copy()
    out["causal_rank"] = pd.to_numeric(out[rank_column], errors="coerce")
    out["source_status"] = data[status_column] if status_column else "provided_metrics"
    if out["case_id"].duplicated().any():
        raise ValueError(f"duplicate case_id values in {path}")
    return out[["case_id", "causal_rank", "source_status"]]


def score_rank(rank: float | None) -> dict[str, float | int]:
    valid = rank is not None and np.isfinite(rank) and rank > 0
    integer_rank = int(rank) if valid else None
    result: dict[str, float | int] = {
        "causal_rank": integer_rank if integer_rank is not None else "",
        "reciprocal_rank": 1.0 / integer_rank if integer_rank else 0.0,
    }
    result.update({f"hit_at_{k}": int(bool(integer_rank and integer_rank <= k)) for k in KS})
    return result


def duplicate_shared_baselines(data: pd.DataFrame) -> pd.DataFrame:
    """Give noise addition and substitution their shared unmodified baseline."""
    baseline = data.loc[(data["experiment"] == "noise") & (data["arm"] == "none")]
    additions = []
    for arm in ("addition", "substitution"):
        copy = baseline.copy()
        copy["arm"] = arm
        additions.append(copy)
    without_shared = data.loc[~((data["experiment"] == "noise") & (data["arm"] == "none"))]
    return pd.concat([without_shared, *additions], ignore_index=True)


def summarize(per_query: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    expanded = duplicate_shared_baselines(per_query).copy()
    if "actual_severity" not in expanded:
        expanded["actual_severity"] = expanded["severity"]
    metric_columns = ["reciprocal_rank", *[f"hit_at_{k}" for k in KS]]
    keys = ["method", "experiment", "arm", "condition", "severity", "source_case_id"]
    per_case = (
        expanded.groupby(keys, as_index=False)
        .agg(**{metric: (metric, "mean") for metric in metric_columns},
             n_perturbation_repeats=("repeat", "nunique"),
             ranked_fraction=("is_ranked", "mean"),
             mean_actual_severity=("actual_severity", "mean"))
    ).copy()
    baseline = (
        per_case.loc[per_case["severity"] == 0,
                     ["method", "experiment", "arm", "source_case_id",
                      "reciprocal_rank", "hit_at_10"]]
        .rename(columns={"reciprocal_rank": "full_mrr", "hit_at_10": "full_hit_at_10"})
    )
    if baseline.duplicated(["method", "experiment", "arm", "source_case_id"]).any():
        raise ValueError("more than one zero-severity baseline condition for an experiment arm")
    per_case = per_case.merge(
        baseline, on=["method", "experiment", "arm", "source_case_id"],
        how="left", validate="many_to_one",
    )
    if per_case[["full_mrr", "full_hit_at_10"]].isna().any().any():
        raise ValueError("an experiment arm has no zero-severity baseline")
    per_case["mrr_change_from_full"] = per_case["reciprocal_rank"] - per_case["full_mrr"]
    per_case["recall_at_10_change_from_full"] = per_case["hit_at_10"] - per_case["full_hit_at_10"]

    group = ["method", "experiment", "arm", "condition", "severity"]
    aggregations = {
        "n_cases": ("source_case_id", "nunique"),
        "n_perturbation_repeats": ("n_perturbation_repeats", "max"),
        "mean_actual_severity": ("mean_actual_severity", "mean"),
        "ranked_fraction": ("ranked_fraction", "mean"),
        "mrr": ("reciprocal_rank", "mean"),
        "mrr_change_from_full": ("mrr_change_from_full", "mean"),
        "recall_at_10_change_from_full": ("recall_at_10_change_from_full", "mean"),
    }
    aggregations.update({f"recall_at_{k}": (f"hit_at_{k}", "mean") for k in KS})
    summary = (
        per_case.groupby(group, as_index=False)
        .agg(**aggregations)
        .sort_values(["experiment", "arm", "method", "severity"])
    )
    summary["recall_at_10_change_from_full_pp"] = 100 * summary["recall_at_10_change_from_full"]

    auc_rows = []
    for keys_value, group_data in per_case.groupby(
        ["method", "experiment", "arm", "source_case_id"], sort=True
    ):
        method, experiment, arm, source_case_id = keys_value
        ordered = group_data.sort_values("severity")
        x = ordered["severity"].to_numpy(float)
        if len(x) < 2 or x[-1] == x[0]:
            continue
        x = (x - x[0]) / (x[-1] - x[0])
        auc_rows.append({
            "method": method, "experiment": experiment, "arm": arm,
            "source_case_id": source_case_id,
            "recall_at_10_auc": float(np.trapz(ordered["hit_at_10"], x)),
            "mrr_auc": float(np.trapz(ordered["reciprocal_rank"], x)),
            "full_recall_at_10": float(ordered.iloc[0]["hit_at_10"]),
            "terminal_recall_at_10": float(ordered.iloc[-1]["hit_at_10"]),
            "full_mrr": float(ordered.iloc[0]["reciprocal_rank"]),
            "terminal_mrr": float(ordered.iloc[-1]["reciprocal_rank"]),
        })
    auc_case = pd.DataFrame(auc_rows)
    if auc_case.empty:
        resilience = pd.DataFrame(columns=[
            "method", "experiment", "arm", "n_cases", "recall_at_10_auc",
            "mrr_auc", "full_recall_at_10", "terminal_recall_at_10",
            "recall_at_10_terminal_change_pp", "full_mrr", "terminal_mrr",
            "mrr_terminal_change",
        ])
    else:
        resilience = (
            auc_case.groupby(["method", "experiment", "arm"], as_index=False)
            .agg(n_cases=("source_case_id", "nunique"),
                 recall_at_10_auc=("recall_at_10_auc", "mean"),
                 mrr_auc=("mrr_auc", "mean"),
                 full_recall_at_10=("full_recall_at_10", "mean"),
                 terminal_recall_at_10=("terminal_recall_at_10", "mean"),
                 full_mrr=("full_mrr", "mean"),
                 terminal_mrr=("terminal_mrr", "mean"))
        )
        resilience["recall_at_10_terminal_change_pp"] = 100 * (
            resilience["terminal_recall_at_10"] - resilience["full_recall_at_10"]
        )
        resilience["mrr_terminal_change"] = resilience["terminal_mrr"] - resilience["full_mrr"]
    return per_case, summary, resilience


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--rankings", type=Path, required=True)
    parser.add_argument("--method-metrics", action="append", type=assignment, default=[])
    parser.add_argument("--methods", default="PhenGeneRanker,Phen2Gene,CADA,GADO")
    parser.add_argument("--hgnc", type=Path)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    methods = [item.strip() for item in args.methods.split(",") if item.strip()]
    if len(methods) != len(set(methods)):
        parser.error("--methods contains duplicates")
    metric_paths = dict(args.method_metrics)
    unknown_metrics = set(metric_paths) - set(methods)
    if unknown_metrics:
        parser.error(f"--method-metrics contains unrequested methods: {sorted(unknown_metrics)}")

    queries = pd.read_csv(args.manifest, sep="\t", dtype=str, keep_default_na=False)
    required = {
        "query_id", "case_id", "source_case_id", "cohort", "causal_gene_normalized",
        "experiment", "arm", "condition", "severity", "actual_severity", "repeat",
    }
    if not required.issubset(queries.columns):
        raise ValueError(f"manifest lacks columns {sorted(required-set(queries.columns))}")
    if queries["query_id"].duplicated().any() or not queries["query_id"].equals(queries["case_id"]):
        raise ValueError("query_id/case_id must be equal and unique")
    queries["severity"] = pd.to_numeric(queries["severity"], errors="raise")
    queries["actual_severity"] = pd.to_numeric(queries["actual_severity"], errors="raise")
    queries["repeat"] = pd.to_numeric(queries["repeat"], errors="raise").astype(int)
    aliases = AliasMap(args.hgnc)
    provided = {method: normalize_metric_file(path).set_index("case_id")
                for method, path in metric_paths.items()}
    for method in methods:
        if method not in provided and not (args.rankings / method).is_dir():
            raise FileNotFoundError(
                f"no ranking directory or --method-metrics source for {method}"
            )

    rows = []
    for method in methods:
        metrics = provided.get(method)
        for query in queries.to_dict("records"):
            query_id_value = query["query_id"]
            rank: float | None = None
            if metrics is not None and query_id_value in metrics.index:
                record = metrics.loc[query_id_value]
                rank_value = record["causal_rank"]
                rank = float(rank_value) if pd.notna(rank_value) else None
                status = str(record["source_status"])
            elif metrics is not None:
                status = "missing_metric_row"
            else:
                genes, ranking_status = read_ranking(
                    args.rankings / method / filename(query_id_value), aliases
                )
                try:
                    rank = float(genes.index(query["causal_gene_normalized"]) + 1)
                    status = "ranked"
                except ValueError:
                    status = ranking_status if ranking_status != "ranked" else "causal_gene_absent"
            result = {column: query[column] for column in required}
            result.update({"method": method, "status": status, "is_ranked": int(rank is not None)})
            result.update(score_rank(rank))
            rows.append(result)
    per_query = pd.DataFrame(rows)
    expected = len(queries)
    counts = per_query.groupby("method")["query_id"].nunique()
    if set(counts.index) != set(methods) or not (counts == expected).all():
        raise ValueError(f"method query denominators are inconsistent: {counts.to_dict()}")
    per_case, summary, resilience = summarize(per_query)
    args.out.mkdir(parents=True, exist_ok=True)
    per_query.to_csv(args.out / "per_query_metrics.tsv", sep="\t", index=False)
    per_case.to_csv(args.out / "per_case_condition_metrics.tsv", sep="\t", index=False)
    summary.to_csv(args.out / "condition_summary.tsv", sep="\t", index=False)
    resilience.to_csv(args.out / "resilience_summary.tsv", sep="\t", index=False)
    status = (
        per_query.groupby(["method", "experiment", "arm", "condition", "status"], as_index=False)
        .size().rename(columns={"size": "n_queries"})
    )
    status.to_csv(args.out / "status_audit.tsv", sep="\t", index=False)
    metadata = {
        "manifest": str(args.manifest), "methods": methods,
        "n_queries_per_method": expected,
        "n_source_cases": int(queries["source_case_id"].nunique()),
        "fixed_denominator": True,
        "missing_or_unranked_rule": "reciprocal_rank=0 and Recall@K=0",
        "repeat_aggregation": "mean within source case and condition before across-case mean",
        "resilience_auc": "trapezoidal AUC over severity normalized separately within each experiment arm",
    }
    (args.out / "evaluation_metadata.json").write_text(json.dumps(metadata, indent=2) + "\n")
    print(f"Evaluated {len(methods)} methods x {expected} queries in {args.out}")


if __name__ == "__main__":
    main()
