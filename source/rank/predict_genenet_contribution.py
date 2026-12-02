#!/usr/bin/env python3
"""Genome-wide PGRanker inference and manuscript input interventions."""
from __future__ import annotations

import argparse
import json
import re
import shutil
from collections import defaultdict
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import yaml
from box import Box
from scipy import sparse

from source.GeneNet import GeneNet
from source.GeneNetContributionData import GeneNetContributionSpec, load_experiment_graph
from source.GeneNetContributionRanker import GeneNetContributionRanker
from source.HPOGeneLookup import HPOGeneLookup, canonical_hpo
from source.evaluation_cutoffs import RECALL_KS_CSV
from source.progress import ProgressReporter


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("experiment_dir", type=Path)
    parser.add_argument("--base-experiment", type=Path, required=True)
    parser.add_argument("--cases", type=Path, required=True)
    parser.add_argument("--hgnc", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--graph-inputs", type=Path, default=Path("data/runtime/PGRanker/graph_inputs"))
    parser.add_argument("--checkpoint", default="best_by_val_hit50.pt")
    parser.add_argument("--chunk", type=int, default=4096)
    parser.add_argument("--ks", default=RECALL_KS_CSV)
    parser.add_argument("--metrics-only", action="store_true")
    parser.add_argument(
        "--final-score-mode",
        choices=("graph",),
        default="graph",
        help="The released PGRanker prediction is the ungated graph score.",
    )
    parser.add_argument(
        "--graph-input-support",
        choices=("lookup", "zero"),
        default="lookup",
        help="Use lookup seeding, or zero it for the same-checkpoint manuscript diagnostic.",
    )
    parser.add_argument(
        "--component-ablation",
        action="store_true",
        help=(
            "Evaluate full, lookup-only, GeneNet-encoder-only, and gated "
            "GeneNet-after-direct-score-removal scores in one pass. Requires "
            "a residual-fusion checkpoint and --metrics-only."
        ),
    )
    parser.add_argument("--overwrite", action="store_true")
    return parser.parse_args()


def _split_symbols(value: str) -> list[str]:
    return [part.strip().upper() for part in str(value).split("|") if part.strip()]


def load_hgnc(path: Path):
    """Return conservative symbol-to-Entrez and complete Entrez-to-symbol maps."""
    frame = pd.read_csv(path, sep="\t", dtype=str, keep_default_na=False)
    required = {"symbol", "entrez_id"}
    if not required.issubset(frame.columns):
        raise ValueError(f"HGNC file lacks {sorted(required-set(frame.columns))}")
    current = {}
    targets = defaultdict(set)
    id_to_symbol = {}
    for row in frame.to_dict("records"):
        symbol = row["symbol"].strip().upper()
        raw_id = row["entrez_id"].strip()
        if not symbol or not raw_id.isdigit():
            continue
        gene_id = int(raw_id)
        current[symbol] = gene_id
        targets[symbol].add(gene_id)
        id_to_symbol.setdefault(gene_id, symbol)
    for row in frame.to_dict("records"):
        symbol = row["symbol"].strip().upper()
        if symbol not in current:
            continue
        for column in ("alias_symbol", "prev_symbol"):
            if column in frame.columns:
                for alias in _split_symbols(row[column]):
                    if alias not in current:
                        targets[alias].add(current[symbol])
    symbol_to_id = {
        symbol: next(iter(ids)) for symbol, ids in targets.items() if len(ids) == 1
    }
    ambiguous = {symbol for symbol, ids in targets.items() if len(ids) > 1}
    return symbol_to_id, id_to_symbol, ambiguous


def deterministic_rank(scores: np.ndarray, gene_ids: np.ndarray, index: int) -> int:
    score = scores[index]
    return 1 + int(np.count_nonzero(scores > score)) + int(np.count_nonzero(
        (scores == score) & (gene_ids < gene_ids[index])
    ))


def component_summary(results: pd.DataFrame, components: tuple[str, ...], ks: list[int]):
    rows = []
    for component in components:
        reciprocal = pd.to_numeric(
            results[f"{component}_reciprocal_rank"], errors="coerce"
        ).fillna(0.0)
        ranks = pd.to_numeric(
            results[f"{component}_causal_gene_rank"], errors="coerce"
        )
        row = {
            "component": component,
            "n_cases": len(results),
            "n_ranked": int(ranks.notna().sum()),
            "MRR": float(reciprocal.mean()),
            "median_causal_rank": float(ranks.median()),
        }
        for k in ks:
            row[f"Hit@{k}"] = float(results[f"{component}_hit_at_{k}"].mean())
        rows.append(row)
    return pd.DataFrame(rows)


def component_support_strata(
    results: pd.DataFrame,
    components: tuple[str, ...],
    ks: list[int],
):
    evaluable = results[results["support_stratum"].isin(["zero", "positive"])]
    rows = []
    for stratum, group in evaluable.groupby("support_stratum", sort=False):
        for component in components:
            ranks = pd.to_numeric(
                group[f"{component}_causal_gene_rank"], errors="coerce"
            )
            row = {
                "support_stratum": stratum,
                "component": component,
                "n_cases": len(group),
                "MRR": float(group[f"{component}_reciprocal_rank"].mean()),
                "median_causal_rank": float(ranks.median()),
            }
            for k in ks:
                row[f"Hit@{k}"] = float(group[f"{component}_hit_at_{k}"].mean())
            rows.append(row)
    return pd.DataFrame(rows)


def main():
    args = parse_args()
    if args.component_ablation and not args.metrics_only:
        raise ValueError("--component-ablation requires --metrics-only")
    experiment = args.experiment_dir.resolve()
    base = args.base_experiment.resolve()
    cases_path = args.cases.resolve()
    out = args.output_dir.resolve()
    if out.exists() and any(out.iterdir()):
        if not args.overwrite:
            raise FileExistsError(f"{out} is non-empty; pass --overwrite")
        shutil.rmtree(out)
    out.mkdir(parents=True, exist_ok=True)
    ranked_dir = out / "ranked_genes"
    if not args.metrics_only:
        ranked_dir.mkdir()

    cases = pd.read_csv(cases_path, sep="\t", dtype=str, keep_default_na=False)
    required = {"case_id", "hpo_terms", "causal_gene"}
    if not required.issubset(cases.columns):
        raise ValueError(f"Cases file lacks {sorted(required-set(cases.columns))}")
    if cases["case_id"].duplicated().any():
        raise ValueError("case_id values must be unique")

    checkpoint_path = experiment / "classification_eval" / args.checkpoint
    payload = torch.load(checkpoint_path, map_location="cpu")
    if payload.get("checkpoint_format") != "genenet_contribution_v1":
        raise ValueError(f"Unsupported checkpoint: {payload.get('checkpoint_format')}")
    spec = GeneNetContributionSpec.from_dict(payload["experiment_spec"])
    training_design = payload.get("training", {})
    final_score_mode = (
        training_design.get("final_score_mode", "full")
        if args.final_score_mode == "auto" else args.final_score_mode
    )
    graph_input_support = (
        training_design.get("graph_input_support", "lookup")
        if args.graph_input_support == "auto" else args.graph_input_support
    )
    if args.component_ablation:
        final_score_mode = "full"  # Extract raw lookup and trained graph components together.
    if args.component_ablation and (
        final_score_mode != "full" or graph_input_support != "lookup"
    ):
        raise ValueError(
            "--component-ablation requires full scoring with lookup graph input"
        )
    graph_inputs = (
        args.graph_inputs.resolve()
        if args.graph_inputs is not None
        else Path(payload["graph_inputs"]).resolve()
    )
    cfg = Box(yaml.safe_load((experiment / "config.yml").read_text()))
    base_cfg = Box(yaml.safe_load((base / "config.yml").read_text()))
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if device.type == "cuda":
        print(f"inference device: cuda ({torch.cuda.get_device_name(0)})", flush=True)
    else:
        print(
            "inference device: cpu (CUDA was unavailable; continuing instead of aborting)",
            flush=True,
        )

    dataset = GeneNet(cfg=base_cfg, experiment_dir=base)
    gene_data = load_experiment_graph(dataset[0], graph_inputs, spec).to(device)
    gene_map = dataset.load_node_index_mapping()
    n_genes = int(gene_data.x.shape[0])
    gene_ids = np.full(n_genes, -1, dtype=np.int64)
    for gene_id, index in gene_map.items():
        gene_ids[int(index)] = int(gene_id)
    if np.any(gene_ids <= 0):
        raise ValueError("Invalid Entrez IDs in GeneNet mapping")
    gene_id_to_index = {int(gene): i for i, gene in enumerate(gene_ids)}

    lookup = HPOGeneLookup.load(experiment / "data" / "processed")
    model = GeneNetContributionRanker(**payload["model_kwargs"]).to(device)
    model.load_state_dict(payload["model_state_dict"])
    model.eval()
    components = ("full", "lookup", "genenet", "genenet_gated")
    if args.component_ablation and model.fusion_mode == "concat":
        raise ValueError(
            "--component-ablation requires a residual_global or residual_adaptive checkpoint"
        )
    symbol_to_id, id_to_symbol, ambiguous = load_hgnc(args.hgnc)
    ks = [int(value) for value in args.ks.split(",") if value.strip()]

    authentic_edges = torch.load(
        graph_inputs / "edge_index_symmetrized.pt", map_location="cpu"
    ).long().numpy()
    authentic_adjacency = sparse.csr_matrix(
        (
            np.ones(authentic_edges.shape[1], dtype=np.uint8),
            (authentic_edges[1], authentic_edges[0]),
        ),
        shape=(n_genes, n_genes),
    )

    rows, excluded = [], []
    progress = ProgressReporter(
        len(cases), f"{payload['condition']} cohort={out.name} inference"
    )
    with torch.no_grad():
        static_embeddings = (
            None if model.is_dynamic else model.encode_genes(gene_data)
        )
        for source_row, case in enumerate(cases.to_dict("records"), 1):
            case_id = case["case_id"].strip()
            raw_terms = [x.strip() for x in case["hpo_terms"].split(";") if x.strip()]
            valid, invalid = [], []
            for term in raw_terms:
                try:
                    valid.append(canonical_hpo(term))
                except ValueError:
                    invalid.append(term)
            valid = sorted(set(valid))
            if not valid:
                excluded.append({"case_id": case_id, "reason": "no_valid_hpo_terms"})
                progress.update(source_row, suffix="excluded_invalid_hpo")
                continue

            hpo_indices = lookup.hpo_indices(valid)
            causal_symbol = case["causal_gene"].strip().upper()
            causal_id = None if causal_symbol in ambiguous else symbol_to_id.get(causal_symbol)
            causal_index = gene_id_to_index.get(causal_id)
            base_row = dict(case)
            base_row.update({
                "source_row": source_row,
                "causal_gene_id": causal_id if causal_id is not None else "",
                "n_hpo_valid": len(valid),
                "n_hpo_in_lookup": len(hpo_indices),
                "invalid_hpo_terms": ";".join(invalid),
                "n_candidates": n_genes,
            })
            if not len(hpo_indices):
                base_row.update({
                    "evaluation_status": "no_hpo_terms_in_lookup",
                    "raw_lookup_rank": "",
                    "causal_direct_support": "",
                    "support_stratum": "unmapped",
                })
                if args.component_ablation:
                    for component in components:
                        base_row[f"{component}_causal_gene_score"] = ""
                        base_row[f"{component}_causal_gene_rank"] = ""
                        base_row[f"{component}_reciprocal_rank"] = 0.0
                        for k in ks:
                            base_row[f"{component}_hit_at_{k}"] = 0
                else:
                    base_row.update({
                        "causal_gene_rank": "",
                        "reciprocal_rank": 0.0,
                    })
                    for k in ks:
                        base_row[f"hit_at_{k}"] = 0
                rows.append(base_row)
                progress.update(source_row, suffix="miss_no_indexed_hpo")
                continue

            support_np = lookup.support(valid)
            support = torch.as_tensor(
                support_np, device=device, dtype=torch.float32
            )
            hpo = torch.as_tensor(
                hpo_indices, device=device, dtype=torch.long
            )
            encoder_support = (
                support if graph_input_support == "lookup"
                else torch.zeros_like(support)
            )
            embeddings = (
                model.encode_genes(gene_data, encoder_support)
                if model.is_dynamic else static_embeddings
            )
            if args.component_ablation:
                score_map = {
                    name: values.float().cpu().numpy()
                    for name, values in model.score_all_genes_components(
                        embeddings, hpo, support, args.chunk
                    ).items()
                }
            elif final_score_mode == "graph":
                scores = model.score_all_genes_graph(
                    embeddings, hpo, args.chunk
                ).float().cpu().numpy()
            else:
                scores = model.score_all_genes(
                    embeddings, hpo, support, args.chunk
                ).float().cpu().numpy()

            rank = (
                deterministic_rank(scores, gene_ids, causal_index)
                if not args.component_ablation and causal_index is not None else None
            )
            raw_rank = deterministic_rank(support_np, gene_ids, causal_index) if causal_index is not None else None
            if causal_symbol in ambiguous:
                status = "ambiguous_causal_symbol"
            elif causal_id is None:
                status = "causal_symbol_not_in_hgnc"
            elif causal_index is None:
                status = "causal_gene_not_in_candidate_pool"
            else:
                status = "evaluated"
            causal_support = support_np[causal_index] if causal_index is not None else None
            base_row.update({
                "evaluation_status": status,
                "raw_lookup_rank": raw_rank if raw_rank is not None else "",
                "causal_direct_support": causal_support if causal_support is not None else "",
                "support_stratum": (
                    "positive" if causal_support is not None and causal_support > 0
                    else "zero" if causal_support is not None else "unmapped"
                ),
            })
            if args.component_ablation:
                component_ranks = {}
                for component in components:
                    component_rank = (
                        deterministic_rank(
                            score_map[component], gene_ids, causal_index
                        ) if causal_index is not None else None
                    )
                    component_ranks[component] = component_rank
                    base_row[f"{component}_causal_gene_score"] = (
                        float(score_map[component][causal_index])
                        if causal_index is not None else ""
                    )
                    base_row[f"{component}_causal_gene_rank"] = (
                        component_rank if component_rank is not None else ""
                    )
                    base_row[f"{component}_reciprocal_rank"] = (
                        1.0 / component_rank if component_rank else 0.0
                    )
                    for k in ks:
                        base_row[f"{component}_hit_at_{k}"] = int(
                            component_rank is not None and component_rank <= k
                        )
                if causal_index is not None:
                    base_row["genenet_vs_lookup_rank_improvement"] = (
                        component_ranks["lookup"] - component_ranks["genenet"]
                    )
                    base_row["full_vs_lookup_rank_improvement"] = (
                        component_ranks["lookup"] - component_ranks["full"]
                    )
                    base_row["genenet_vs_lookup_rr_difference"] = (
                        base_row["genenet_reciprocal_rank"]
                        - base_row["lookup_reciprocal_rank"]
                    )
                    base_row["full_vs_lookup_rr_difference"] = (
                        base_row["full_reciprocal_rank"]
                        - base_row["lookup_reciprocal_rank"]
                    )
            else:
                base_row.update({
                    "causal_gene_rank": rank if rank is not None else "",
                    "reciprocal_rank": 1.0 / rank if rank else 0.0,
                })
            if causal_index is not None:
                neighbors = authentic_adjacency.getrow(causal_index).indices
                neighbor_support = support_np[neighbors]
                base_row.update({
                    "causal_humannet_degree": int(len(neighbors)),
                    "neighbor_support_sum": float(neighbor_support.sum()),
                    "neighbor_support_max": float(neighbor_support.max()) if len(neighbors) else 0.0,
                    "neighbors_with_support": int(np.count_nonzero(neighbor_support)),
                })
            if not args.component_ablation:
                for k in ks:
                    base_row[f"hit_at_{k}"] = int(rank is not None and rank <= k)
            rows.append(base_row)

            if not args.metrics_only:
                order = np.lexsort((gene_ids, -scores))
                ranked = gene_ids[order]
                pd.DataFrame({
                    "case_id": case_id,
                    "rank": np.arange(1, n_genes + 1),
                    "gene_id": ranked,
                    "gene_symbol": [id_to_symbol.get(int(g), f"ENTREZ:{g}") for g in ranked],
                    "score": scores[order],
                    "raw_direct_hpo_support": support_np[order],
                    "is_causal_gene": (ranked == causal_id).astype(int) if causal_id else 0,
                }).to_csv(ranked_dir / f"{source_row:04d}.tsv", sep="\t", index=False)
            progress.update(source_row)

    progress.finish()

    results = pd.DataFrame(rows)
    result_name = (
        "per_case_component_results.tsv"
        if args.component_ablation else "per_case_results.tsv"
    )
    results.to_csv(out / result_name, sep="\t", index=False)
    pd.DataFrame(excluded, columns=["case_id", "reason"]).to_csv(
        out / "excluded.tsv", sep="\t", index=False
    )
    if args.component_ablation:
        component_metrics = component_summary(results, components, ks)
        support_metrics = component_support_strata(results, components, ks)
        component_metrics.to_csv(
            out / "component_metrics.tsv", sep="\t", index=False
        )
        support_metrics.to_csv(
            out / "component_support_strata.tsv", sep="\t", index=False
        )
        summary = {
            "method": "GeneNetContributionRanker component ablation",
            "condition": payload["condition"],
            "seed": int(payload["training"]["seed"]),
            "experiment_spec": spec.to_dict(),
            "n_input": len(cases),
            "n_benchmark_cases": len(results),
            "n_invalid_hpo_excluded": len(excluded),
            "components": component_metrics.to_dict("records"),
            "n_candidates": n_genes,
        }
        (out / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
        print(json.dumps(summary, indent=2))
        return

    reciprocal = pd.to_numeric(results.get("reciprocal_rank"), errors="coerce").fillna(0)
    ranks = pd.to_numeric(results.get("causal_gene_rank"), errors="coerce").fillna(n_genes + 1)
    summary = {
        "method": "GeneNetContributionRanker",
        "condition": payload["condition"],
        "final_score_mode": final_score_mode,
        "graph_input_support": graph_input_support,
        "experiment_spec": spec.to_dict(),
        "n_input": len(cases),
        "n_benchmark_cases": len(results),
        "n_invalid_hpo_excluded": len(excluded),
        "n_ranked": int(pd.to_numeric(results.get("causal_gene_rank"), errors="coerce").notna().sum()),
        "MRR": float(reciprocal.mean()) if len(results) else None,
        "median_causal_rank_fixed": float(ranks.median()) if len(results) else None,
        "hits": {f"Hit@{k}": float(results[f"hit_at_{k}"].mean()) for k in ks},
        "n_candidates": n_genes,
    }
    (out / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
