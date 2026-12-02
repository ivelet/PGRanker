#!/usr/bin/env python3
"""Compatibility inference entry point for the bundled CADA 0.0.1 assets."""
from __future__ import annotations

import argparse
import csv
import os
import pickle
import sys
from pathlib import Path

from gensim.models import Word2Vec
import numpy as np


def write_ranking(output: Path, phenotype_mean: np.ndarray, genes: list[tuple], topn: int) -> None:
    scores = [
        (node, gene_name, float(np.dot(phenotype_mean, vector)))
        for node, gene_name, vector in genes
    ]
    # Python's stable sort preserves the graph-node tie order used by the
    # original single-query implementation.
    scores.sort(key=lambda row: row[2], reverse=True)
    output.parent.mkdir(parents=True, exist_ok=True)
    temporary = output.with_name(f".{output.name}.{os.getpid()}.tmp")
    with temporary.open("w") as fh:
        fh.write("rank\tgene_id\tgene_name\tscore\n")
        for rank, (gene_id, gene_name, score) in enumerate(scores[:topn], 1):
            fh.write(f"{rank}\t{gene_id}\t{gene_name}\t{score}\n")
    temporary.replace(output)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--cada-dir", required=True)
    p.add_argument("--hpo-terms")
    p.add_argument("--output")
    p.add_argument("--write-vocabulary",
                   help="Write the model's recognized HPO IDs and exit")
    p.add_argument("--topn", type=int, default=100000)
    p.add_argument("--weighted", action="store_true")
    p.add_argument("--batch-input",
                   help="TSV with case_id, comma-separated hpo_terms, and output columns")
    p.add_argument("--batch-status", help="Optional per-query batch status TSV")
    args = p.parse_args()
    root = Path(args.cada_dir)
    kind = "weighted" if args.weighted else "unweighted"
    model = Word2Vec.load(str(root / "models" / kind / "node2vec.model"))
    if args.write_vocabulary:
        keys = (model.wv.key_to_index.keys() if hasattr(model.wv, "key_to_index")
                else model.wv.vocab.keys())
        terms = sorted(key for key in keys if str(key).startswith("HP:"))
        output = Path(args.write_vocabulary)
        output.parent.mkdir(parents=True, exist_ok=True)
        output.write_text("\n".join(terms) + ("\n" if terms else ""))
        return
    with open(root / "data" / "processed" / "knowledge_graph" / kind / "train100.gpickle", "rb") as fh:
        graph = pickle.load(fh)
    with open(root / "data" / "raw" / "ids" / "gene_id_name.dict", "rb") as fh:
        gene_names = pickle.load(fh)
    genes = [
        (node, gene_names[node], model.wv[node])
        for node in graph.nodes()
        if node.startswith("Entrez:") and node in gene_names and node in model.wv
    ]

    def rank_one(terms: list[str], output: Path) -> None:
        missing = [term for term in terms if term not in model.wv]
        if missing:
            raise ValueError("HPO terms absent from CADA model: " + ",".join(missing))
        phenotype_mean = np.mean([model.wv[term] for term in terms], axis=0)
        write_ranking(output, phenotype_mean, genes, args.topn)

    if args.batch_input:
        statuses = []
        with Path(args.batch_input).open(newline="") as fh:
            rows = list(csv.DictReader(fh, delimiter="\t"))
        required = {"case_id", "hpo_terms", "output"}
        if not rows or not required.issubset(rows[0]):
            raise ValueError(f"batch input must contain columns {sorted(required)}")
        for row in rows:
            item = {"case_id": row["case_id"], "output": row["output"]}
            try:
                terms = [term for term in row["hpo_terms"].split(",") if term]
                rank_one(terms, Path(row["output"]))
                item["status"] = "completed"
            except Exception as exc:
                item["status"] = "failed"
                item["error"] = str(exc)
            statuses.append(item)
        if args.batch_status:
            status_path = Path(args.batch_status)
            status_path.parent.mkdir(parents=True, exist_ok=True)
            with status_path.open("w", newline="") as fh:
                writer = csv.DictWriter(
                    fh, fieldnames=("case_id", "output", "status", "error"),
                    delimiter="\t", extrasaction="ignore",
                )
                writer.writeheader()
                writer.writerows(statuses)
        failures = [item for item in statuses if item["status"] == "failed"]
        if failures:
            print(
                f"{len(failures)} of {len(statuses)} batch queries failed; "
                f"first failure: {failures[0]}",
                file=sys.stderr,
            )
        return

    if not args.hpo_terms or not args.output:
        p.error("--hpo-terms and --output are required for single-query ranking")
    rank_one(args.hpo_terms.split(","), Path(args.output))


if __name__ == "__main__":
    main()
