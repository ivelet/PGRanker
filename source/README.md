# Released PGRanker implementation

Only the manuscript architecture, its joint training, the reported input
interventions and the three external comparison methods are retained.

The model is `GeneNetContributionRanker` in `GeneNetContributionRanker.py`.
Its historical filename/class name and component keys preserve compatibility
with the original frozen checkpoint dictionaries. Only the dynamic residual
GAT with lookup seeding, confidence-weighted top-50 edges and adaptive auxiliary
training objective is accepted. `genenet` is the canonical graph prediction;
`full` is the auxiliary joint-training score, not the manuscript prediction.

`GeneNet.py` loads the frozen gene ordering/source edges with a one-column node
placeholder. The old HPO/pathway node-feature matrices and disease encoder are
not needed by the lookup-seeded model. `HPOGeneLookup.py` constructs direct
support and `train/training_utils.py` contains shared frozen-split helpers.

`release_workflow.py` separates rebuilding tables/figures from saved predictions
from running model inference or retraining. The root README gives exact commands.
