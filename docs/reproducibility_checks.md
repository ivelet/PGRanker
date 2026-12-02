# Reproducibility verification

The release contains only the manuscript PGRanker implementation, its reported
comparisons/interventions and the inputs needed to rebuild the saved results.

## Numerical results and installation

- Installed `environment/analysis_requirements.txt` in a fresh Linux Python 3.12
  virtual environment; `pip check` passed.
- Rebuilt Tables 1–5, Supplementary Tables S1–S3 and Figures 2–3 from a clean
  copy containing only release files, without PyTorch, checkpoints or a GPU.
- Compared the generated numerical tables and Table 1 LaTeX with the reference
  rebuild; they were identical.
- All 10 unit tests passed, covering seed aggregation, fixed-denominator misses,
  case alignment, bootstrap row order, data hashes, clinical field boundaries,
  disjoint training splits and source import dependencies.

## Model and frozen resources

- Strictly loaded each original seed checkpoint into the released and original
  implementations. Graph embeddings, graph-ranking scores and joint training
  scores were bitwise identical on the same CPU graph/support/query input.
- Ran a seed-42 Benchmark-277 case through the released CPU inference command
  and reproduced its saved causal rank of 1.
- Rebuilt source edges, symmetric/top-50 graph tensors and the direct lookup
  from frozen raw resources; all tensors and lookup values matched exactly.
- Published checkpoint copies replace only the obsolete absolute `graph_inputs`
  metadata path. Tensor storage and every other ZIP entry are byte-identical;
  original and published hashes are recorded in the model provenance directory.
- Runtime archive entries use relative paths and omit local account ownership.
  The SHA-256 sidecar verifies the archive, and the runtime manifest verifies
  each extracted resource and checkpoint.

## Limits

Saved-results reconstruction is distinct from rerunning baseline software,
running new model inference or training new checkpoints. The original external
baseline resource bundles are separate installations; their frozen causal ranks
are included for numerical reproduction.

Full GPU retraining, complete fresh cohort inference and a fresh installation
of the full Conda/PyTorch environment were not repeated. The installed model
environment was used for runtime checks. Training stochasticity and hardware
differences can change newly trained weights; released predictions remain the
exact reference for the manuscript results.

Clinical case IDs are 01–21. Release tables retain the HPO terms and causal genes
used in the study, and exclude clinical names, original clinical identifiers,
free text and candidate lists. Automated scans found no obvious credentials or
private cluster paths in release text inputs or runtime metadata.

No project license has been selected. Third-party resources retain their
upstream distribution terms; this technical verification does not establish
redistribution permission.
