#!/usr/bin/env python3
"""Train the manuscript PGRanker model with its original joint objective."""
from __future__ import annotations

import argparse
import copy
import json
import random
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
import yaml
from box import Box
from scipy import sparse

from source.GeneNet import GeneNet
from source.GeneNetContributionData import (
    EDGE_MODES,
    FEATURE_MODES,
    GeneNetContributionSpec,
    load_experiment_graph,
)
from source.GeneNetContributionRanker import (
    ENCODER_MODES,
    FUSION_MODES,
    GeneNetContributionRanker,
)
from source.HPOGeneLookup import HPOGeneLookup, load_hpo_by_omim
from source.OMIMQueryRankingDataset import OMIMQuery
from source.RankingMetrics import summarize
from source.evaluation_cutoffs import RECALL_KS
from source.progress import ProgressReporter, format_duration
from source.train.training_utils import (
    cget,
    load_ids,
    load_truth,
    metrics_from_scores,
    padded_hpo_batch,
)


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("experiment_dir", type=Path)
    parser.add_argument("--base-experiment", type=Path, required=True)
    parser.add_argument("--graph-inputs", type=Path, required=True)
    parser.add_argument("--condition", choices=("candidate_authentic",), required=True)
    parser.add_argument("--encoder-mode", choices=ENCODER_MODES, required=True)
    parser.add_argument("--feature-mode", choices=FEATURE_MODES, required=True)
    parser.add_argument("--edge-mode", choices=EDGE_MODES, required=True)
    parser.add_argument("--seed", type=int, choices=(42,43,44), required=True)
    parser.add_argument("--gat-layers", type=int, default=1)
    parser.add_argument("--gat-residual", action="store_true")
    parser.add_argument("--gat-use-edge-attr", action="store_true")
    parser.add_argument("--fusion-mode", choices=FUSION_MODES, default="residual_adaptive")
    parser.add_argument("--negative-mode", choices=("mixed_hard",), default="mixed_hard")
    parser.add_argument("--support-mask-probability", type=float, default=0.2)
    parser.add_argument("--rescue-fraction", type=float, default=0.5)
    parser.add_argument("--residual-beta-init", type=float, default=0.10)
    parser.add_argument("--graph-gate-init", type=float, default=0.05)
    parser.add_argument(
        "--final-score-mode",
        choices=("full",),
        default="full",
        help="Train/rank with the original fused score or the graph pathway alone.",
    )
    parser.add_argument(
        "--graph-input-support",
        choices=("lookup",),
        default="lookup",
        help="Seed the dynamic graph with lookup support or no lookup support.",
    )
    parser.set_defaults(use_direct_hpo_support=True)
    return parser.parse_args()


def seed_all(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def build_queries(ids, truth, hpo_by_omim, gene_id_to_index, lookup):
    queries = []
    for omim_id in ids:
        positives = np.asarray(
            [
                gene_id_to_index[gene]
                for gene in truth.get(omim_id, set())
                if gene in gene_id_to_index
            ],
            dtype=np.int64,
        )
        hpo_indices = lookup.hpo_indices(hpo_by_omim.get(omim_id, set()))
        if len(positives) and len(hpo_indices):
            queries.append(OMIMQuery(omim_id, hpo_indices, positives))
            lookup.support_by_omim[omim_id] = lookup.support(
                hpo_by_omim.get(omim_id, set())
            )
    return queries


def neighbor_index(edge_index: torch.Tensor, n_genes: int) -> sparse.csr_matrix:
    edges = edge_index.detach().cpu().numpy()
    matrix = sparse.csr_matrix(
        (
            np.ones(edges.shape[1], dtype=np.uint8),
            (edges[0], edges[1]),
        ),
        shape=(n_genes, n_genes),
    )
    matrix.sum_duplicates()
    return matrix


def _take_unique(
    pool: np.ndarray,
    count: int,
    excluded: np.ndarray,
    rng: np.random.Generator,
) -> np.ndarray:
    pool = np.asarray(pool, dtype=np.int64)
    eligible = pool[~excluded[pool]] if len(pool) else pool
    if not len(eligible) or count <= 0:
        return np.empty(0, dtype=np.int64)
    chosen = rng.choice(eligible, size=min(count, len(eligible)), replace=False)
    excluded[chosen] = True
    return np.asarray(chosen, dtype=np.int64)


def sample_training_query(
    query: OMIMQuery,
    n_negatives: int,
    n_genes: int,
    support: np.ndarray,
    neighbors: sparse.csr_matrix | None,
    negative_mode: str,
    support_mask_probability: float,
    force_rescue_positive: bool,
    rng: np.random.Generator,
) -> tuple[OMIMQuery, np.ndarray, np.ndarray]:
    positives = np.asarray(query.positive_gene_indices, dtype=np.int64)
    zero_positives = positives[support[positives] <= 0]
    positive_pool = zero_positives if force_rescue_positive and len(zero_positives) else positives
    positive = int(rng.choice(positive_pool))
    excluded = np.zeros(n_genes, dtype=bool)
    excluded[positives] = True

    if negative_mode == "random":
        available = getattr(query, "negative_gene_indices", None)
        if available is None:
            available = np.flatnonzero(~excluded).astype(np.int64, copy=False)
            query.negative_gene_indices = available
        negatives = rng.choice(
            available, size=min(n_negatives, len(available)), replace=False
        ).astype(np.int64, copy=False)
    else:
        quota = n_negatives // 4
        remainder = n_negatives - 3 * quota
        supported = np.flatnonzero(support > 0).astype(np.int64, copy=False)
        top_supported = supported[
            np.argsort(-support[supported], kind="stable")
        ] if len(supported) else supported
        graph_neighbors = (
            neighbors.indices[neighbors.indptr[positive]:neighbors.indptr[positive + 1]]
            if neighbors is not None else np.empty(0, dtype=np.int64)
        )
        random_pool = np.arange(n_genes, dtype=np.int64)
        parts = [
            _take_unique(supported, quota, excluded, rng),
            _take_unique(graph_neighbors, quota, excluded, rng),
            _take_unique(top_supported, quota, excluded, rng),
            _take_unique(random_pool, remainder, excluded, rng),
        ]
        chosen = np.concatenate(parts)
        if len(chosen) < n_negatives:
            chosen = np.concatenate([
                chosen,
                _take_unique(random_pool, n_negatives - len(chosen), excluded, rng),
            ])
        negatives = chosen
        rng.shuffle(negatives)

    training_support = support
    if support_mask_probability > 0 and rng.random() < support_mask_probability:
        training_support = support.copy()
        training_support[positives] = 0.0
    candidates = np.concatenate([
        np.asarray([positive], dtype=np.int64), negatives
    ])
    return query, candidates, training_support


def epoch_query_plan(
    queries: list[OMIMQuery],
    lookup: HPOGeneLookup,
    neighbors: sparse.csr_matrix | None,
    rescue_fraction: float,
    rng: np.random.Generator,
) -> list[tuple[OMIMQuery, bool]]:
    if rescue_fraction <= 0:
        return [(queries[index], False) for index in rng.permutation(len(queries))]
    rescue = []
    for query in queries:
        support = lookup.support_by_omim[query.omim_id]
        eligible = []
        for positive in query.positive_gene_indices:
            if support[positive] > 0:
                continue
            if neighbors is None:
                eligible.append(int(positive))
                continue
            adjacent = neighbors.indices[
                neighbors.indptr[positive]:neighbors.indptr[positive + 1]
            ]
            if len(adjacent) and np.any(support[adjacent] > 0):
                eligible.append(int(positive))
        if eligible:
            rescue.append(query)
    if not rescue:
        raise ValueError(
            "rescue_fraction was requested but no zero-support positive with a "
            "supported HumanNet neighbor was found"
        )
    n_rescue = min(len(queries), int(round(len(queries) * rescue_fraction)))
    plan = [
        (rescue[index], True)
        for index in rng.integers(0, len(rescue), size=n_rescue)
    ]
    remaining = len(queries) - n_rescue
    plan.extend(
        (queries[index], False)
        for index in rng.choice(len(queries), size=remaining, replace=False)
    )
    rng.shuffle(plan)
    return plan


def evaluate(
    model,
    gene_data,
    queries,
    gene_ids,
    lookup,
    device,
    ks,
    chunk,
    use_amp,
    amp_dtype,
    query_batch_size,
    progress_label,
    final_score_mode="full",
    graph_input_support="lookup",
):
    model.eval()
    rows = []
    with torch.no_grad(), torch.autocast(
        device_type=device.type, dtype=amp_dtype, enabled=use_amp
    ):
        if model.is_dynamic:
            progress = ProgressReporter(len(queries), progress_label)
            for query_number, query in enumerate(queries, 1):
                support = torch.as_tensor(
                    lookup.support_by_omim[query.omim_id],
                    device=device,
                    dtype=torch.float32,
                )
                encoder_support = (
                    support if graph_input_support == "lookup"
                    else torch.zeros_like(support)
                )
                embeddings = model.encode_genes(gene_data, encoder_support)
                hpo = torch.as_tensor(
                    query.hpo_indices, device=device, dtype=torch.long
                )
                if final_score_mode == "graph":
                    scores = model.score_all_genes_graph(
                        embeddings, hpo, chunk
                    ).float().cpu().numpy()
                else:
                    scores = model.score_all_genes(
                        embeddings, hpo, support, chunk
                    ).float().cpu().numpy()
                rows.append(metrics_from_scores(query, scores, gene_ids, ks))
                progress.update(query_number)
            progress.finish()
        else:
            embeddings = model.encode_genes(gene_data)
            progress = ProgressReporter(len(queries), progress_label)
            for start in range(0, len(queries), query_batch_size):
                query_batch = queries[start:start + query_batch_size]
                hpo, mask = padded_hpo_batch(query_batch, device)
                query_embeddings = model.encode_queries(hpo, mask)
                support = torch.as_tensor(
                    np.stack([
                        lookup.support_by_omim[query.omim_id]
                        for query in query_batch
                    ]),
                    device=device,
                    dtype=torch.float32,
                )
                score_batch = model.score_all_genes_batch(
                    embeddings, query_embeddings, support, chunk
                ).float().cpu().numpy()
                rows.extend(
                    metrics_from_scores(query, scores, gene_ids, ks)
                    for query, scores in zip(query_batch, score_batch)
                )
                progress.update(start + len(query_batch))
            progress.finish()
    return pd.DataFrame(rows)


def checkpoint_payload(
    model_state_dict, model_kwargs, spec, condition, graph_inputs, seed,
    negatives, training_design,
):
    return {
        "checkpoint_format": "genenet_contribution_v1",
        "model_state_dict": model_state_dict,
        "model_kwargs": model_kwargs,
        "experiment_spec": spec.to_dict(),
        "condition": condition,
        "graph_inputs": str(Path(graph_inputs).resolve()),
        "training": {
            "seed": int(seed),
            "negatives_per_positive": int(negatives),
            **training_design,
        },
    }


def main():
    args = parse_args()
    if not 0.0 <= args.support_mask_probability <= 1.0:
        raise ValueError("support-mask-probability must be between 0 and 1")
    if not 0.0 <= args.rescue_fraction <= 1.0:
        raise ValueError("rescue-fraction must be between 0 and 1")
    if args.final_score_mode == "graph" and args.fusion_mode == "concat":
        raise ValueError("--final-score-mode graph requires residual fusion")
    if args.graph_input_support == "zero" and args.encoder_mode not in {
        "dynamic_gat", "dynamic_residual_gat"
    }:
        raise ValueError("--graph-input-support zero requires a dynamic encoder")
    experiment = args.experiment_dir.resolve()
    base = args.base_experiment.resolve()
    graph_inputs = args.graph_inputs.resolve()
    output = experiment / "classification_eval"
    output.mkdir(parents=True, exist_ok=True)
    if (output / "metrics.json").exists():
        raise FileExistsError(
            f"Completed result exists at {output/'metrics.json'}; use a fresh run directory"
        )

    cfg = Box(yaml.safe_load((experiment / "config.yml").read_text()))
    base_cfg = Box(yaml.safe_load((base / "config.yml").read_text()))
    spec = GeneNetContributionSpec(
        encoder_mode=args.encoder_mode,
        feature_mode=args.feature_mode,
        edge_mode=args.edge_mode,
        use_direct_hpo_support=args.use_direct_hpo_support,
        seed=args.seed,
    )
    spec.validate()
    seed_all(args.seed)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    use_amp = bool(cget(cfg, "train.use_amp", True)) and device.type == "cuda"
    amp_dtype = (
        torch.bfloat16
        if device.type == "cuda" and torch.cuda.is_bf16_supported()
        else torch.float16
    )
    if device.type == "cuda":
        torch.set_float32_matmul_precision("high")
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True

    gene_dataset = GeneNet(cfg=base_cfg, experiment_dir=base)
    gene_data = load_experiment_graph(
        gene_dataset[0], graph_inputs, spec
    ).to(device)
    # GeneNet changes the global seed while loading historical data.
    seed_all(args.seed)

    gene_map = gene_dataset.load_node_index_mapping()
    n_genes = int(gene_data.x.shape[0])
    gene_ids = np.full(n_genes, -1, dtype=np.int64)
    for gene_id, index in gene_map.items():
        gene_ids[int(index)] = int(gene_id)
    if np.any(gene_ids <= 0):
        raise ValueError("GeneNet mapping contains invalid Entrez IDs")
    gene_id_to_index = {int(gene): i for i, gene in enumerate(gene_ids)}

    lookup = HPOGeneLookup.load(experiment / "data" / "processed")
    lookup.support_by_omim = {}
    hpoa_path = Path(cget(
        cfg,
        "data.hpoa_path",
        cget(base_cfg, "disease_net.hpoa_path", "data/runtime/PGRanker/resources/phenotype.hpoa"),
    ))
    truth_path = Path(cget(
        cfg,
        "data.all_omim_associations_path",
        cget(base_cfg, "evaluation.all_omim_associations_path", "data/runtime/PGRanker/resources/all_omim_associations.tsv"),
    ))
    hpo_by_omim = load_hpo_by_omim(hpoa_path)
    truth = load_truth(truth_path)
    train_queries = build_queries(
        load_ids(base / "classification_eval" / "train_omims.tsv"),
        truth, hpo_by_omim, gene_id_to_index, lookup,
    )
    val_queries = build_queries(
        load_ids(base / "classification_eval" / "val_omims.tsv"),
        truth, hpo_by_omim, gene_id_to_index, lookup,
    )
    test_queries = build_queries(
        load_ids(base / "classification_eval" / "test_omims.tsv"),
        truth, hpo_by_omim, gene_id_to_index, lookup,
    )

    authentic_neighbors = None
    if args.negative_mode == "mixed_hard" or args.rescue_fraction > 0:
        authentic_edges = torch.load(
            graph_inputs / "edge_index_symmetrized.pt", map_location="cpu"
        ).long()
        authentic_neighbors = neighbor_index(authentic_edges, n_genes)

    model_kwargs = {
        "gene_feature_dim": int(gene_data.x.shape[1]),
        "n_hpo_terms": int(lookup.n_hpo),
        "n_genes": n_genes,
        "hidden_dim": int(cget(cfg, "model.hidden_dim", 256)),
        "gat_heads": int(cget(cfg, "model.gat_heads", 4)),
        "dropout": float(cget(cfg, "model.dropout", 0.25)),
        "encoder_mode": spec.encoder_mode,
        "use_direct_hpo_support": spec.use_direct_hpo_support,
        "gat_layers": args.gat_layers,
        "gat_residual": args.gat_residual,
        "gat_use_edge_attr": args.gat_use_edge_attr,
        "fusion_mode": args.fusion_mode,
        "residual_beta_init": args.residual_beta_init,
        "graph_gate_init": args.graph_gate_init,
    }
    model = GeneNetContributionRanker(**model_kwargs).to(device)
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=float(cget(cfg, "train.lr", 1e-3)),
        weight_decay=float(cget(cfg, "train.weight_decay", 1e-4)),
    )
    scaler = torch.cuda.amp.GradScaler(
        enabled=use_amp and amp_dtype == torch.float16
    )

    negatives = int(cget(cfg, "train.negatives_per_positive", 1024))
    batch_size = int(cget(cfg, "train.batch_size", 32))
    eval_batch_size = int(cget(cfg, "train.eval_batch_size", 1))
    max_epochs = int(cget(cfg, "train.max_epochs", 100))
    patience = int(cget(cfg, "train.patience", 15))
    chunk = int(cget(cfg, "train.score_chunk", 4096))
    ks = list(RECALL_KS)
    rng = np.random.default_rng(args.seed)
    best_state = None
    best_hit50 = -1.0
    best_mrr = -1.0
    wait = 0
    history = []
    run_started = time.perf_counter()
    training_design = {
        "final_score_mode": args.final_score_mode,
        "graph_input_support": args.graph_input_support,
        "negative_mode": args.negative_mode,
        "support_mask_probability": args.support_mask_probability,
        "rescue_fraction": args.rescue_fraction,
        "hard_negative_composition": (
            "25% nonzero-support; 25% authentic-HumanNet neighbor; "
            "25% highest-support competitor; 25% random"
            if args.negative_mode == "mixed_hard" else "uniform random"
        ),
    }

    print(json.dumps({
        "condition": args.condition,
        "spec": spec.to_dict(),
        "device": str(device),
        "precision": str(amp_dtype) if use_amp else "float32",
        "queries": [len(train_queries), len(val_queries), len(test_queries)],
        "parameters": sum(p.numel() for p in model.parameters()),
        "training_design": training_design,
    }, indent=2))

    for epoch in range(1, max_epochs + 1):
        if device.type == "cuda":
            torch.cuda.reset_peak_memory_stats(device)
            torch.cuda.synchronize(device)
        started = time.perf_counter()
        model.train()
        plan = epoch_query_plan(
            train_queries, lookup, authentic_neighbors,
            args.rescue_fraction, rng,
        )
        losses = []
        epoch_progress = ProgressReporter(
            len(train_queries),
            f"{args.condition} seed={args.seed} epoch={epoch}/{max_epochs} train",
        )
        completed_queries = 0

        for start in range(0, len(plan), batch_size):
            selected = plan[start:start + batch_size]
            sampled = [
                sample_training_query(
                    query,
                    negatives,
                    n_genes,
                    lookup.support_by_omim[query.omim_id],
                    authentic_neighbors,
                    args.negative_mode,
                    args.support_mask_probability,
                    force_rescue,
                    rng,
                )
                for query, force_rescue in selected
            ]
            optimizer.zero_grad(set_to_none=True)

            if model.is_dynamic:
                # Backpropagate each query immediately so a batch does not retain
                # multiple full-graph activation graphs. Gradients accumulate and
                # one optimizer step is still made per configured effective batch.
                batch_loss = 0.0
                for query, candidates_np, support_np in sampled:
                    support = torch.as_tensor(
                        support_np,
                        device=device,
                        dtype=torch.float32,
                    )
                    candidates = torch.as_tensor(
                        candidates_np, device=device, dtype=torch.long
                    )
                    hpo = torch.as_tensor(
                        query.hpo_indices, device=device, dtype=torch.long
                    )
                    with torch.autocast(
                        device_type=device.type, dtype=amp_dtype, enabled=use_amp
                    ):
                        encoder_support = (
                            support if args.graph_input_support == "lookup"
                            else torch.zeros_like(support)
                        )
                        embeddings = model.encode_genes(
                            gene_data, encoder_support
                        )
                        if args.final_score_mode == "graph":
                            scores = model.score_graph_candidates(
                                embeddings, hpo, candidates
                            )
                        else:
                            scores = model.score_candidates(
                                embeddings, hpo, candidates, support
                            )
                        raw_loss = F.cross_entropy(
                            scores.unsqueeze(0),
                            torch.zeros(1, dtype=torch.long, device=device),
                        )
                        loss = raw_loss / len(sampled)
                    scaler.scale(loss).backward()
                    batch_loss += float(raw_loss.item())
                    completed_queries += 1
                    epoch_progress.update(completed_queries)
                losses.append(batch_loss / len(sampled))
            else:
                with torch.autocast(
                    device_type=device.type, dtype=amp_dtype, enabled=use_amp
                ):
                    embeddings = model.encode_genes(gene_data)
                    hpo, mask = padded_hpo_batch(
                        [item[0] for item in sampled], device
                    )
                    query_embeddings = model.encode_queries(hpo, mask)
                    candidates_np = np.stack([item[1] for item in sampled])
                    candidates = torch.as_tensor(
                        candidates_np, device=device, dtype=torch.long
                    )
                    support_values = torch.as_tensor(
                        np.stack([
                            training_support[candidate]
                            for query, candidate, training_support in sampled
                        ]),
                        device=device,
                        dtype=torch.float32,
                    )
                    scores = model.score_candidate_batch(
                        embeddings, query_embeddings, candidates, support_values
                    )
                    loss = F.cross_entropy(
                        scores,
                        torch.zeros(len(sampled), dtype=torch.long, device=device),
                    )
                scaler.scale(loss).backward()
                losses.append(float(loss.item()))
                completed_queries += len(sampled)
                epoch_progress.update(completed_queries)

            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=5.0)
            scaler.step(optimizer)
            scaler.update()

        epoch_progress.finish()

        if device.type == "cuda":
            torch.cuda.synchronize(device)
        train_seconds = time.perf_counter() - started
        validation_started = time.perf_counter()
        validation = evaluate(
            model, gene_data, val_queries, gene_ids, lookup, device, ks,
            chunk, use_amp, amp_dtype, eval_batch_size,
            f"{args.condition} seed={args.seed} epoch={epoch}/{max_epochs} validation",
            args.final_score_mode,
            args.graph_input_support,
        )
        validation_summary = summarize(validation, ks)
        validation_seconds = time.perf_counter() - validation_started
        hit50 = float(validation_summary["hit_rate@50"])
        mrr = float(validation_summary["MRR"])
        peak_memory_gib = (
            torch.cuda.max_memory_allocated(device) / 1024**3
            if device.type == "cuda" else 0.0
        )
        history.append({
            "epoch": epoch,
            "train_loss": float(np.mean(losses)),
            "val_hit50": hit50,
            "val_mrr": mrr,
            "train_seconds": train_seconds,
            "validation_seconds": validation_seconds,
            "peak_gpu_memory_gib": peak_memory_gib,
        })
        print(
            f"epoch={epoch:03d} loss={np.mean(losses):.5f} "
            f"val_hit50={hit50:.5f} val_mrr={mrr:.5f} "
            f"train_s={train_seconds:.1f} val_s={validation_seconds:.1f} "
            f"peak_gpu_gib={peak_memory_gib:.2f}",
            flush=True,
        )
        better = hit50 > best_hit50 or (hit50 == best_hit50 and mrr > best_mrr)
        if better:
            best_hit50, best_mrr, wait = hit50, mrr, 0
            best_state = copy.deepcopy(model.state_dict())
            portable_state = {
                name: value.detach().cpu().clone()
                for name, value in best_state.items()
            }
            torch.save(
                checkpoint_payload(
                    portable_state, model_kwargs, spec, args.condition,
                    graph_inputs, args.seed, negatives, training_design,
                ),
                output / "best_by_val_hit50.pt",
            )
            del portable_state
        else:
            wait += 1
        mean_epoch_seconds = (time.perf_counter() - run_started) / epoch
        maximum_eta = mean_epoch_seconds * (max_epochs - epoch)
        patience_eta = mean_epoch_seconds * max(0, patience - wait)
        print(
            f"progress condition={args.condition} seed={args.seed} "
            f"epoch={epoch}/{max_epochs} early_stop_wait={wait}/{patience} "
            f"elapsed={format_duration(time.perf_counter()-run_started)} "
            f"eta_if_patience_exhausts={format_duration(patience_eta)} "
            f"eta_to_max_epochs={format_duration(maximum_eta)}",
            flush=True,
        )
        if wait >= patience:
            break

    if best_state is None:
        raise RuntimeError("Training did not produce a checkpoint")
    pd.DataFrame(history).to_csv(
        output / "training_history.tsv", sep="\t", index=False
    )
    model.load_state_dict(best_state)
    test = evaluate(
        model, gene_data, test_queries, gene_ids, lookup, device, ks,
        chunk, use_amp, amp_dtype, eval_batch_size,
        f"{args.condition} seed={args.seed} held-out OMIM test",
        args.final_score_mode,
        args.graph_input_support,
    )
    test.to_csv(output / "test_fullpool_results.tsv", sep="\t", index=False)
    report = {
        "method": "GeneNetContributionRanker",
        "condition": args.condition,
        "experiment_spec": spec.to_dict(),
        "best_val_hit50": best_hit50,
        "best_val_mrr": best_mrr,
        "test": summarize(test, ks),
        "n_train_queries": len(train_queries),
        "n_val_queries": len(val_queries),
        "n_test_queries": len(test_queries),
        "seed": args.seed,
        "batch_size": batch_size,
        "eval_batch_size": 1 if model.is_dynamic else eval_batch_size,
        "negatives_per_positive": negatives,
        "training_design": training_design,
        "parameters": sum(p.numel() for p in model.parameters()),
        "training_precision": str(amp_dtype) if use_amp else "float32",
    }
    (output / "metrics.json").write_text(json.dumps(report, indent=2) + "\n")
    (experiment / "experiment_spec.json").write_text(
        json.dumps(spec.to_dict(), indent=2) + "\n"
    )
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
