# Reported phenotype perturbation experiment

Use the exact frozen query manifest in `data/release/perturbations/` to reproduce
the paper. It contains the 231 Benchmark-277 cases with at least five HPO terms,
four severity conditions per regime, and the original repeat identifiers.
Random term removal, addition and substitution were repeated 20 times per case;
ancestor replacement is deterministic. Parameters/resources remain frozen.

`source.perturbation.prepare` implements query generation from the normalized
benchmark and frozen HPO ontology. Its recognized-vocabulary arguments must match
the original resources; preparing with a different ontology or vocabulary is not
an exact replacement for the frozen query manifest.

`source.perturbation.evaluate` accepts provided causal-rank TSVs for all four
methods, preserving misses and the common denominator. The release workflow
uses fresh PGR inference plus frozen external-method causal ranks, without
requiring the earlier PGR model or full external-ranking directories.

Average repeats within each patient/condition, and average PGR results across
seeds 42, 43 and 44. AUC is trapezoidal integration over normalized **nominal**
severity, calculated per case before averaging. Trajectory x-axes show mean
actual percentages changed; these are distinct from the integration coordinate.
The ancestor comparisons include unsupported-ontology queries as misses.

Figure 3 comprises four trajectories (a-d) and the grouped absolute Recall@10
AUC chart (e). Supplementary Table S2 reports Recall@10 and MRR AUC. The release
does not generate the unreported exploratory forest plots or extra experiments.
