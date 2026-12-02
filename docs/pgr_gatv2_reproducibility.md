# PGRanker manuscript reproducibility record

The internal artifact identifier is PGRv2 and the historical condition is
candidate_authentic. The release includes only that architecture and the
manuscript's raw-lookup and zero-input comparisons. Its frozen checkpoints were
jointly trained with the direct branch and adaptive gate, and selected using
validation Recall@50 with MRR as tie-breaker. Inference uses the ungated
lookup-seeded graph score. Do not retrain with a graph-only objective and call
that an exact reproduction of the published checkpoint.

## Commands and manuscript mapping

```bash
PYTHON=python3 bash scripts/reproduce_all_manuscript_pgrv2.sh check
PYTHON=python3 bash scripts/reproduce_all_manuscript_pgrv2.sh reproduce
```

This rebuilds saved numerical results without model inference or a GPU.
`--results` and `--plots` choose new output directories. `aggregate` uses existing
predictions without restoring the frozen snapshots. `benchmark`, `ablation`,
`perturbation` and `clinical` run new inference using the runtime archive;
`--seed 42` selects one seed. `all` runs those four inference stages and then
aggregates. `train --seed 42` retrains into `models/retrained/seed_42`, and
`prepare` reconstructs graph/lookup inputs in a new result directory.

| Manuscript item | Source | Output |
|---|---|---|
| Table 1 | Canonical Benchmark-277 per-seed ranks and frozen external ranks | benchmark_277/comparison/benchmark_277_performance_table.tsv and .tex |
| Table 2 | Same benchmark full-model ranks, raw_lookup_rank and same-checkpoint zero-input ranks | tables/table_2.tsv and .tex |
| Tables 3-4 | Specified patient cases, lookup ranks and mean model ranks | tables/table_3 and table_4 |
| Table 5 | Seed-level clinical ranks; fixed external ranks | tables/table_5 |
| Supplementary Table S1 | Frozen model specification and configuration | tables/table_S1 |
| Supplementary Table S2 | Mean case-level normalized trajectory AUC | tables/table_S2 |
| Supplementary Table S3 | Clinical per-case mean RR and mean ranks | tables/table_S3 |
| Figure 2 | Three-seed Benchmark-277 summary and Recall@1..100 indicators | benchmark_277_combined.svg/.pdf/.eps |
| Figure 3 | Four perturbation trajectories and absolute AUC | phenotype_perturbation_main.svg/.pdf/.eps |
| Figure 1 | Method schematic helper | source.plot.plot_pgrv2_architecture |

Table paths are relative to `results/release/PGRanker/`; plots are under
`plots/manuscript/PGRv2/`. The editable journal-layout manuscript is not included.
Supplementary Table S1 is generated from `models/PGRv2/model_spec.json` (exported
from the frozen checkpoint) and the canonical training configuration.

## Aggregation and rounding

All evaluated cases stay in the denominator. Misses contribute zero reciprocal
rank and zero hit indicators. Aggregate MRR and Recall@k are the mean of
seed-level metrics across 42, 43 and 44. A missing causal rank is assigned 21,593
before calculating **each seed's median**; the three medians are then averaged.
This produces 73.333333 for the full model, displayed as 73. It is not the
median of case-averaged ranks. Raw lookup has fixed-denominator median 87.
The zero-input diagnostic has mean seed median 7103.666667, displayed as 7,104.

MRR is displayed to four decimals and recall percentages to two decimals.
Tables 3-4 use patient-level mean ranks rounded to integers, then calculate
bracketed changes and percentage improvement from the displayed integers, as
specified in the manuscript table footnotes. Supplementary Table S3 averages
reciprocal ranks directly, not the reciprocal of an averaged rank.

## Manuscript Table 1 confidence intervals

`source.plot.build_manuscript_table1` is the sole current Table 1 generator.
The standalone wrapper is `scripts/build_manuscript_table1.sh`; the release
workflow calls the same function. The original four method columns, caption,
labels and boldface are preserved, and a separate PGR-only 95% CI column is
added. See `source/plot/templates/benchmark_277_table1.tex`.

Average each case's RR and hit indicators across seeds first. Sort string case
IDs in ascending order, draw a `(2000,277)` integer index array with replacement
using `numpy.default_rng(42)` (PCG64), and reuse that array for all seven PGR
metrics. Take the 2.5th and 97.5th percentiles of the resampled case means using
linear quantile interpolation. No seed resampling or retraining is performed.

These are pointwise, unadjusted intervals for PGR performance, conditional on
the three fixed models. They quantify case-sampling uncertainty, not uncertainty
in a paired advantage over a baseline or training-seed variability. Case sampling
assumes sufficiently independent cases and does not explicitly model shared
family/source-report dependencies. CI overlap is not the paired comparison test.

The paired tests use each case's seed-averaged PGR RR minus baseline RR, with
Wilcoxon `alternative='greater'`, `zero_method='pratt'`, `method='auto'`, followed
by Holm correction across the three external baselines. These tests concern RR
distributions and do not establish significance for each individual recall cutoff.

| Metric | PGR estimate | 95% CI |
|---|---:|---:|
| MRR | 0.1918 | [0.1518, 0.2343] |
| Recall@1 | 13.96% | [9.99%, 18.41%] |
| Recall@5 | 24.19% | [19.49%, 29.36%] |
| Recall@10 | 27.92% | [22.98%, 33.21%] |
| Recall@20 | 33.21% | [28.04%, 38.75%] |
| Recall@50 | 44.77% | [39.11%, 50.54%] |
| Recall@100 | 54.03% | [48.50%, 59.69%] |

The generator saves unrounded numeric values, versions, input hashes and
bootstrap settings in its numeric TSV and metadata JSON alongside the table.
These settings reproduce the previously agreed Table 1 CI column; inclusion of
that optional column is a manuscript reporting choice, not a prerequisite for
the existing Wilcoxon comparisons.

Suggested Methods wording if that column is included:

> For PGRanker in Table 1, we estimated pointwise 95% confidence intervals for
> Recall@k and MRR using a percentile bootstrap with 2,000 case-level resamples
> (bootstrap random seed 42). Each resample contained M = 277 cases drawn with
> replacement. Per-case reciprocal ranks and top-k indicators were first averaged
> across seeds 42, 43, and 44; confidence limits were the 2.5th and 97.5th
> percentiles of the resampled metric distributions. These intervals quantify
> case-sampling uncertainty conditional on the three trained models. Pairwise
> comparisons with each baseline used a one-sided Wilcoxon signed-rank test on
> paired per-case reciprocal ranks, with the alternative that PGRanker produced
> higher reciprocal ranks, handling zero differences using the Pratt procedure.
> The three resulting p-values were adjusted using the Holm procedure.

## Runtime resources and retraining

The frozen model/resource hashes are in `models/PGRv2/runtime_manifest.json` and
`models/registry.tsv`. The runtime bundle uses only canonical lookup tensors,
the symmetric and top-50 graphs, minimal source edges/gene mapping, HPO/OMIM
resources and three checkpoints. Legacy pathway/SVD features, static GAT models,
disease-network encoders, alternative graph conditions and clinical candidate
reranking are neither used nor distributed as release dependencies.

The graph loader preserves the frozen gene ordering and seed reset while avoiding
the old 738 MB dense node-feature tensor. The released model retains original
state-dictionary keys and operation order. The checkpoint metadata now uses a portable graph-input path; all trained
tensor storage is unchanged. See `provenance/portable_checkpoints.json` under
`models/PGRv2/` for original and published hashes.
