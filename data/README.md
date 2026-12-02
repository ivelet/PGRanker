# PGRanker data inventory

## Included in Git: data/release

`manifest.json` identifies every curated file by relative path, source-at-freeze,
SHA-256 and size. Source-at-freeze paths are provenance, not runtime dependencies.

- `benchmark_277/cases_281.tsv`: original input cohort; four cases without usable
  HPO terms are excluded, retaining the fixed 277-case denominator.
- `benchmark_277/case_manifest.tsv`: normalized case/cohort metadata.
- `baselines/benchmark_277.tsv`: frozen causal ranks/RR/hit indicators for GADO,
  Phen2Gene and CADA only. No earlier PGR model predictions are included.
- `perturbations/query_manifest.tsv.gz`: exact queries from the reported
  231-case, four-regime experiment, including repeat identifiers and actual
  perturbation severity. Use this file for exact manuscript reproduction.
- `baselines/perturbations/`: frozen external-method causal ranks for those
  exact queries. Unsupported queries remain misses, not exclusions.
- `clinical_21/cases.tsv`: only case IDs 01-21, HPO terms and causal genes;
  free-text descriptions, names/source identifiers and clinical candidate lists
  are excluded. The two TMEM67 patients remain separate cases.
- `baselines/clinical_21.tsv`: external-method causal ranks for those 21 cases.
- `training_splits/`: frozen OMIM train/validation/test identifiers.
- `gene_id_index_mapping.tsv`: exact Entrez-ID ordering of the 21,592-gene pool.
- `predictions/`: compressed seed-level manuscript predictions/analysis inputs.
  These enable exact CPU-only reconstruction of tables and figures without
  requiring new training or inference. Clinical prediction IDs use 01-21.
  The component snapshots retain only the raw lookup ranks and case keys used
  by Tables 2–4; unreported component scores are excluded.

The clinical IDs follow the supplementary-table order. Relative paths in the
source-at-freeze audit refer to the maintainer's original experiment tree;
they are not required to run this release.

## Separate, ignored runtime archive

`models/PGRv2/runtime_manifest.json` lists the exact required tensors and frozen
resources, their sizes and hashes. `scripts/package_runtime.py` packages only
those files into a local archive for separate distribution:

- three frozen `best_by_val_hit50.pt` checkpoints;
- symmetric confidence-weighted HumanNet edges, top-50 edges and weights;
- the direct HPO–gene lookup and its exact gene/HPO indices;
- source HumanNet-XC-V3, HPO ontology, phenotype annotations, phenotype-to-gene
  associations and OMIM gene–disease truth;
- minimal source-edge/gene-order inputs and frozen OMIM splits for preprocessing.

The canonical graph has 21,592 genes and 1,170,568 directed message-passing
edges after top-50 pruning and restored symmetry. The frozen lookup has 8,419
HPO terms and 557,803 nonzero associations. Version/source metadata and hashes
in the manifests identify the resources; substituting current online releases
is not an exact reproduction of the manuscript.

The runtime archive is not committed to Git or uploaded automatically. A fresh
clone can reproduce saved numerical results immediately after installing the
analysis dependencies; model inference/retraining additionally needs this archive.
External resources retain their upstream distribution terms.

## External baseline execution

Frozen baseline causal ranks are sufficient for the manuscript comparisons.
Rerunning external software additionally requires its original resource bundles:
Phen2Gene 1.2.3-2-g47ab30a / commit 47ab30a with the January 2021 H2GKB; CADA
0.0.1 / commit 56e42ec with the unweighted G100 embeddings and 2019-09-06
ontology; GADO 1.0.4 with its original bundle and 2020-08-11 ontology.

The adapters expose their required file locations explicitly:

```bash
python -m source.benchmark.run_baseline --help  # Phen2Gene
python -m source.benchmark.run_cada --help
python -m source.benchmark.run_gado --help
```

Install and run these external tools in their own compatible environments.
`cada_compat.py` requires gensim in the external CADA environment; optional
spreadsheet conversion via `tsv_workbook.py` requires openpyxl. Neither is
required to reproduce the released baseline comparisons from saved causal ranks.
