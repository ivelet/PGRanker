from __future__ import annotations
import numpy as np
import pandas as pd

def rank_metrics(omim_id, true_gene_ids, ranked_gene_ids, ks):
    pos = {int(g): i + 1 for i, g in enumerate(ranked_gene_ids)}
    ranks = sorted(pos[g] for g in true_gene_ids if g in pos)
    best = ranks[0] if ranks else None
    row = {
        "omim_id": str(omim_id),
        "evaluation_status": "scored_truth_ranked" if best is not None else "scored_truth_out_of_pool",
        "n_truth_genes": len(true_gene_ids),
        "n_truth_genes_in_candidate_pool": len(ranks),
        "best_rank": best,
        "reciprocal_rank": 1.0 / best if best else 0.0,
        "all_true_ranks": ",".join(map(str, ranks)),
        "n_candidates": len(ranked_gene_ids),
    }
    for k in ks: row[f"hit@{k}"] = int(best is not None and best <= k)
    return row

def summarize(df, ks):
    result = {"n_evaluated": int(len(df)), "MRR": float(df["reciprocal_rank"].mean())}
    ranked = df.loc[df["best_rank"].notna(), "best_rank"]
    result["median_best_rank_among_ranked_truth"] = float(ranked.median()) if len(ranked) else None
    for k in ks: result[f"hit_rate@{k}"] = float(df[f"hit@{k}"].mean())
    return result
