"""Frozen-split and evaluation helpers for PGRanker training."""
import numpy as np
import pandas as pd
import torch
from source.HPOGeneLookup import canonical_omim

def cget(cfg, key, default):
    current = cfg
    try:
        for part in key.split("."):
            current = current[part]
        return default if current is None else current
    except Exception:
        return default

def load_ids(path):
    df = pd.read_csv(path, sep="\t")
    column = "omim_id" if "omim_id" in df.columns else df.columns[0]
    return [canonical_omim(value) for value in df[column]]

def load_truth(path):
    df = pd.read_csv(path, sep="\t")
    columns = {str(column).lower(): column for column in df.columns}

    truth = df[
        [
            columns.get("gene_id", df.columns[0]),
            columns.get("omim_id", df.columns[1]),
        ]
    ].copy()
    truth.columns = ["gene_id", "omim_id"]

    truth["gene_id"] = pd.to_numeric(truth["gene_id"], errors="coerce")
    truth = truth.dropna()
    truth["gene_id"] = truth["gene_id"].astype(int)
    truth["omim_id"] = truth["omim_id"].map(canonical_omim)

    return truth.groupby("omim_id")["gene_id"].apply(
        lambda values: set(map(int, values))
    ).to_dict()

def padded_hpo_batch(queries, device):
    width = max(len(query.hpo_indices) for query in queries)
    indices = torch.zeros((len(queries), width), dtype=torch.long, device=device)
    mask = torch.zeros((len(queries), width), dtype=torch.bool, device=device)
    for row, query in enumerate(queries):
        length = len(query.hpo_indices)
        indices[row, :length] = torch.as_tensor(
            query.hpo_indices, dtype=torch.long, device=device
        )
        mask[row, :length] = True
    return indices, mask

def metrics_from_scores(query, scores, gene_ids, ks):
    """Exact deterministic ranks without sorting the complete gene universe."""
    ranks = []
    for index in query.positive_gene_indices:
        index = int(index)
        score = scores[index]
        rank = 1 + int(np.count_nonzero(scores > score))
        rank += int(np.count_nonzero((scores == score) & (gene_ids < gene_ids[index])))
        ranks.append(rank)
    ranks.sort()
    best = ranks[0] if ranks else None
    row = {
        "omim_id": query.omim_id,
        "evaluation_status": "scored_truth_ranked" if best else "scored_truth_out_of_pool",
        "n_truth_genes": len(query.positive_gene_indices),
        "n_truth_genes_in_candidate_pool": len(ranks),
        "best_rank": best,
        "reciprocal_rank": 1.0 / best if best else 0.0,
        "all_true_ranks": ",".join(map(str, ranks)),
        "n_candidates": len(gene_ids),
    }
    for k in ks:
        row[f"hit@{k}"] = int(best is not None and best <= k)
    return row
