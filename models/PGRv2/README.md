# PGRanker frozen checkpoints

`PGRv2` is the internal artifact name for the manuscript PGRanker model.
`models/registry.tsv` lists the three frozen checkpoint paths and SHA-256 hashes
for seeds 42, 43 and 44. `runtime_manifest.json` lists the required external
runtime resources. Tensors and runtime links are ignored by Git.

Inference uses `final_score_mode=graph`, `graph_input_support=lookup`; these are
the released inference CLI defaults. The auxiliary direct scorer and adaptive
gate are retained because the saved checkpoints were trained with their joint
objective. They do not form the final manuscript prediction rule.

`provenance/pgranker_condition.tsv` has exactly one row: `candidate_authentic`.
`provenance/pgranker_config.yml` contains its numerical training settings with
portable runtime paths. Seed configs retain those same settings.

Published checkpoints replace an obsolete absolute `graph_inputs` metadata path
with `data/runtime/PGRanker/graph_inputs`. All trained tensor storage is unchanged;
`provenance/portable_checkpoints.json` records original and published hashes.

After unpacking the separate runtime archive, run
`bash scripts/materialize_canonical_models.sh` to create the graph/lookup links
and verify resource and checkpoint hashes. Retraining writes to `models/retrained`
by default and never overwrites these frozen checkpoints.
