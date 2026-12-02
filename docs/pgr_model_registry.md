# Released model identities

The only released model is PGRanker (internal artifact name PGRv2), condition
candidate_authentic, seeds 42, 43 and 44. See `models/registry.tsv` for published and original
checkpoint SHA-256 hashes and `models/PGRv2/runtime_manifest.json` for input assets.

The final score is the ungated graph head with direct lookup as the graph's node
input. The saved auxiliary scorer and adaptive gate were needed by the original
joint training objective. Strict zero-lookup evaluation changes the input to the
same frozen model; it does not denote a new trained architecture. Raw direct
lookup is a deterministic comparator. Only the manuscript model is included in the release registry.
