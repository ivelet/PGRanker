"""Query-level sampling utilities for cold-OMIM ranking."""
from __future__ import annotations
from dataclasses import dataclass
import numpy as np

@dataclass
class OMIMQuery:
    omim_id: str
    hpo_indices: np.ndarray
    positive_gene_indices: np.ndarray


def sample_query_batch(queries, n_negatives: int, n_genes: int, rng: np.random.Generator):
    """One positive + sampled non-positive genes per selected query."""
    batch = []
    for query in queries:
        positive = int(rng.choice(query.positive_gene_indices))
        available = getattr(query, "negative_gene_indices", None)
        if available is None:
            positive_mask = np.ones(n_genes, dtype=bool)
            positive_mask[query.positive_gene_indices] = False
            available = np.flatnonzero(positive_mask).astype(np.int64, copy=False)
            # Cache the immutable pool; it is reused for every epoch.
            query.negative_gene_indices = available
        negatives = rng.choice(available, size=min(n_negatives, len(available)), replace=False)
        candidates = np.concatenate([[positive], negatives]).astype(np.int64)
        batch.append((query, candidates))
    return batch
