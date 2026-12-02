# PGRanker

PGRanker ranks 21,592 candidate genes from a patient's HPO terms without variant
information. Direct phenotype–gene support initializes patient-specific node
representations; one confidence-weighted residual graph-attention layer updates
those representations, and a learned scorer combines them with an
attention-pooled phenotype query.

This release contains only the manuscript model and its reported benchmarks,
input interventions, phenotype perturbations and independent 21-case evaluation.
The internal artifact name `PGRv2` and condition name `candidate_authentic` are
retained to identify the original checkpoints. The method is **PGRanker**.

Preprint: [PGRanker: Enhancing Phenotype Knowledge with Graph Learning for
Mendelian Gene Prioritization](https://doi.org/10.64898/2026.03.11.711106).

## Get the code

```bash
git clone https://github.com/ivelet/PGRanker.git
cd PGRanker
```

## Rebuild manuscript results without training or a GPU

The approximately 5 MB of compressed, frozen inputs under `data/release/` are
included in Git. They contain the benchmark cases, deidentified clinical cases,
external-method causal ranks, exact perturbation queries, frozen OMIM splits,
and the three-seed predictions needed to rebuild the reported numerical results.

Use Python 3.11 or newer. Install the CPU-only analysis dependencies in an
isolated environment and run from the repository root:

```bash
python3 -m venv .venv-analysis
source .venv-analysis/bin/activate
python3 -m pip install -r environment/analysis_requirements.txt
PYTHON=python3 bash scripts/reproduce_all_manuscript_pgrv2.sh check
PYTHON=python3 bash scripts/reproduce_all_manuscript_pgrv2.sh reproduce
```

This analysis installation and the complete saved-results rebuild were tested
in a fresh Linux environment with Python 3.12. Model installation below uses
Python 3.11 and was checked with the existing runtime environment.

`reproduce` restores missing saved predictions and regenerates:

- Table 1, including its PGR-only case-bootstrap CI column and paired tests;
- Tables 2–4: full model, raw direct lookup, zero-lookup intervention and cases;
- Table 5 and Supplementary Table S3: the independent 21-case evaluation;
- Supplementary Table S1: frozen model and training settings;
- Supplementary Table S2: phenotype-perturbation AUC values;
- Figure 2: Recall@1–100 above MRR and median-rank bars;
- Figure 3: four phenotype-degradation trajectories above the grouped AUC chart.

Numerical outputs and LaTeX tables go to `results/release/PGRanker/`.
Figure 2 is written to
`plots/manuscript/PGRv2/benchmark_277/benchmark_277_combined.{svg,pdf,eps}`;
Figure 3 to
`plots/manuscript/PGRv2/phenotype_perturbation/phenotype_perturbation_main.{svg,pdf,eps}`.
The diagrams and numerical tables are separate artifacts; the repository does
not include the editable manuscript's journal-layout source.

Choose a new output directory to keep an existing analysis separate:

```bash
PYTHON=python3 bash scripts/reproduce_all_manuscript_pgrv2.sh reproduce \
  --results results/release/check_run --plots results/release/check_run/figures
```

Use `aggregate` instead of `reproduce` to summarize new inference outputs without
restoring the frozen predictions. Existing prediction files are never silently
replaced. See [the reproduction record](docs/pgr_gatv2_reproducibility.md) for
aggregation rules, statistical interpretation and the figure/table map.

## Model installation and runtime assets

For model inference, preprocessing or retraining:

```bash
bash scripts/install.sh
conda activate "$PWD/.conda/envs/PGRanker_env"
export PYTHON="$CONDA_PREFIX/bin/python"
```

The environment pins the locally checked package versions, including PyTorch
2.3.1 and PyTorch Geometric 2.5.3. Installation itself requires package downloads.
The CPU-only numerical reproduction above does not require PyTorch.

Checkpoints and frozen external resources are **not in Git**. The intended
runtime asset is `PGRanker-runtime.tar.gz` on the `v1.0.0` GitHub release. Once
that release asset has been uploaded, download and verify it from the repository
root:

```bash
curl --fail --location --output PGRanker-runtime.tar.gz \
  https://github.com/ivelet/PGRanker/releases/download/v1.0.0/PGRanker-runtime.tar.gz
curl --fail --location --output PGRanker-runtime.tar.gz.sha256 \
  https://github.com/ivelet/PGRanker/releases/download/v1.0.0/PGRanker-runtime.tar.gz.sha256
sha256sum --check PGRanker-runtime.tar.gz.sha256
tar -xzf PGRanker-runtime.tar.gz
bash scripts/materialize_canonical_models.sh
bash scripts/reproduce_all_manuscript_pgrv2.sh check --runtime
```

A missing release asset affects model inference and training; the saved-results
rebuild above is complete using Git files alone. Exact runtime file hashes are
in `models/PGRv2/runtime_manifest.json`; [the data inventory](data/README.md)
describes the resources and separate external baseline installations.
Maintainers can build the archive with
`python3 scripts/package_runtime.py --out dev/PGRanker-runtime.tar.gz`.
The script does not upload files.

## Run the released model and its manuscript experiments

Canonical inference uses `final_score_mode=graph` and `graph_input_support=lookup`.
The inference CLI defaults to these settings. The auxiliary direct scorer and
adaptive gate remain in the model because they were used by the original joint
training objective; the released prediction is the ungated graph score.

Run the four reported inference stages using the frozen checkpoints:

```bash
bash scripts/reproduce_all_manuscript_pgrv2.sh benchmark
bash scripts/reproduce_all_manuscript_pgrv2.sh ablation
bash scripts/reproduce_all_manuscript_pgrv2.sh perturbation
bash scripts/reproduce_all_manuscript_pgrv2.sh clinical
bash scripts/reproduce_all_manuscript_pgrv2.sh aggregate
```

These commands reuse frozen external-method ranks instead of requiring legacy
PGRv1 results or complete external gene-ranking directories. Training and full
cohort inference should be run on an allocated GPU; CPU inference is supported
but can be slow. Nothing submits scheduler jobs or sends notifications.

For an individual case file (TSV columns `case_id`, `causal_gene`, `hpo_terms`):

```bash
"$PYTHON" -m source.rank.predict_genenet_contribution models/PGRv2/seed_42 \
  --base-experiment data/runtime/PGRanker/base \
  --cases your_cases.tsv \
  --hgnc external/benchmark_tools/hgnc_complete_set.txt \
  --output-dir results/your_cases
```

`causal_gene` is used for evaluation, not supplied to the scoring network.
`--metrics-only` omits full genome-wide ranking files. The zero-lookup condition
is a same-checkpoint input intervention, not an independently trained model.

## Preprocessing and retraining

The runtime archive preserves the exact gene ordering, source edges, lookup,
ontology, phenotype associations, gene–disease truth and train/validation/test
OMIM identifiers. Rebuild the graph and lookup in a new directory with:

```bash
bash scripts/reproduce_all_manuscript_pgrv2.sh prepare \
  --results results/release/preprocessing_check
```

Retrain only the manuscript architecture and original joint objective:

```bash
for seed in 42 43 44; do
  bash scripts/reproduce_all_manuscript_pgrv2.sh train --seed "$seed"
done
```

New checkpoints go to `models/retrained/seed_<seed>/`; frozen checkpoints are
not overwritten. To evaluate them, pass `--model-root models/retrained` to each
inference stage and use a new `--results` directory. Training stochasticity and
hardware/library differences can affect the resulting weights; frozen released
predictions are the exact reference for the manuscript numbers.

## Code and validation

- `source/GeneNetContributionRanker.py`: released model; historical class name
  retained for strict loading of the original state dictionaries.
- `source/train/train_genenet_contribution.py`: original joint training,
  mixed-hard negatives, support masking, rescue sampling and checkpoint selection.
- `source/rank/predict_genenet_contribution.py`: genome-wide inference and the
  manuscript's same-checkpoint input interventions.
- `source/release_workflow.py`: release-only reproduction orchestration.
- `source/evaluate/`: manuscript seed aggregation and table generation.
- `source/plot/` and `source/perturbation/`: Figures 2 and 3 and their input data.
- `source/benchmark/`: adapters for the three external manuscript comparators.

```bash
python3 -m unittest discover -s tests -v
```

Figures 2 and 3 share `source/plot/manuscript_style.py`: DejaVu Serif, 15 pt bold
panel labels, 12 pt axis/tick/legend text and 11.5 pt bold bar annotations.
Both export at 10 inches wide; include them at the same width in the manuscript.
The method schematic helper is `python -m source.plot.plot_pgrv2_architecture`.

The [verification record](docs/reproducibility_checks.md) describes the checks
performed and their limits. No project license has been selected for this
release. Third-party resources retain their upstream terms.
