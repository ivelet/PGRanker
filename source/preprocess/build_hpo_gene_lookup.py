#!/usr/bin/env python3
"""Build the PGRanker HPO-to-gene lookup from frozen HPO resources."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
import yaml
from box import Box

from source.GeneNet import GeneNet
from source.HPOGeneLookup import (
    build_lookup_from_local_resource,
    canonical_omim,
    load_hpo_by_omim,
)


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("experiment_dir", type=Path)
    p.add_argument(
        "--base-experiment",
        type=Path,
        required=True,
        help="Frozen PGRanker gene ordering, source edges and OMIM splits.",
    )
    p.add_argument(
        "--hpoa",
        type=Path,
        default=Path("data/runtime/PGRanker/resources/phenotype.hpoa"),
    )
    p.add_argument(
        "--phenotype-to-genes",
        type=Path,
        default=Path("data/runtime/PGRanker/resources/phenotype_to_genes.txt"),
    )
    p.add_argument("--overwrite", action="store_true")
    return p.parse_args()


def split_omims(base: Path) -> set[str]:
    result = set()
    for name in ("train_omims.tsv", "val_omims.tsv", "test_omims.tsv"):
        path = base / "classification_eval" / name
        if not path.is_file():
            raise FileNotFoundError(path)
        df = pd.read_csv(path, sep="\t")
        col = "omim_id" if "omim_id" in df.columns else df.columns[0]
        result.update(canonical_omim(value) for value in df[col])
    return result


def main():
    args = parse_args()
    experiment_dir = args.experiment_dir.resolve()
    base = args.base_experiment.resolve()
    out = experiment_dir / "data" / "processed"

    if out.exists() and any(out.iterdir()):
        if not args.overwrite:
            raise FileExistsError(
                f"{out} is non-empty. Re-run with --overwrite only to replace the failed/old lookup."
            )
    out.mkdir(parents=True, exist_ok=True)

    if not args.hpoa.is_file():
        raise FileNotFoundError(f"HPOA not found: {args.hpoa}")
    if not args.phenotype_to_genes.is_file():
        raise FileNotFoundError(
            f"phenotype_to_genes file not found: {args.phenotype_to_genes}"
        )

    cfg = Box(yaml.safe_load((base / "config.yml").read_text()))
    gene_dataset = GeneNet(cfg=cfg, experiment_dir=base)
    n_genes = int(gene_dataset[0].x.shape[0])
    gene_map = gene_dataset.load_node_index_mapping()

    gene_id_by_idx = np.full(n_genes, -1, dtype=np.int64)
    for gene_id, index in gene_map.items():
        try:
            gene_id_by_idx[int(index)] = int(gene_id)
        except (TypeError, ValueError):
            continue
    if (gene_id_by_idx <= 0).any():
        raise ValueError("GeneNet mapping has invalid/unmapped node IDs.")

    hpo_by_omim = load_hpo_by_omim(args.hpoa)
    frozen_omims = split_omims(base)
    required_hpo = sorted(
        {term for omim in frozen_omims for term in hpo_by_omim.get(omim, set())}
    )
    if not required_hpo:
        example = sorted(list(frozen_omims))[:5]
        raise ValueError(
            "No HPO terms matched frozen OMIM IDs. "
            f"Example split OMIM IDs: {example}; "
            f"example HPOA OMIM IDs: {sorted(hpo_by_omim)[:5]}"
        )

    lookup, term_audit = build_lookup_from_local_resource(
        args.phenotype_to_genes, required_hpo, gene_id_by_idx
    )
    lookup.save(out)
    term_audit.to_csv(out / "hpo_term_file_audit.tsv", sep="\t", index=False)

    coverage_rows = []
    for omim in sorted(frozen_omims):
        terms = hpo_by_omim.get(omim, set())
        indices = lookup.hpo_indices(terms)
        support = lookup.support(terms)
        coverage_rows.append(
            {
                "omim_id": omim,
                "n_hpo_terms": int(len(terms)),
                "n_hpo_terms_found_in_lookup": int(len(indices)),
                "n_genes_with_direct_hpo_support": int((support > 0).sum()),
            }
        )
    coverage = pd.DataFrame(coverage_rows)
    coverage.to_csv(out / "hpo_gene_coverage.tsv", sep="\t", index=False)

    manifest = {
        "base_experiment": str(base),
        "hpoa": str(args.hpoa.resolve()),
        "phenotype_to_genes": str(args.phenotype_to_genes.resolve()),
        "n_frozen_omims": len(frozen_omims),
        "n_hpo_terms_in_frozen_split": int(len(required_hpo)),
        "n_hpo_terms_in_lookup": int(lookup.n_hpo),
        "n_genes": int(lookup.n_genes),
        "n_nonzero_hpo_gene_edges": int(lookup.matrix.nnz),
        "omims_with_any_hpo_term": int((coverage["n_hpo_terms"] > 0).sum()),
        "omims_with_any_direct_hpo_gene_support": int(
            (coverage["n_genes_with_direct_hpo_support"] > 0).sum()
        ),
    }
    (out / "hpo_gene_lookup_manifest.json").write_text(
        json.dumps(manifest, indent=2)
    )
    print(json.dumps(manifest, indent=2))
    print(f"Wrote lookup to {out}")


if __name__ == "__main__":
    main()
