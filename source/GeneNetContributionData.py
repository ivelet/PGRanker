"""Frozen graph specification for the manuscript PGRanker model."""
from dataclasses import asdict, dataclass
from pathlib import Path
import torch

FEATURE_MODES = ("dynamic",)
EDGE_MODES = ("topk50_weighted",)


@dataclass(frozen=True)
class GeneNetContributionSpec:
    encoder_mode: str
    feature_mode: str
    edge_mode: str
    use_direct_hpo_support: bool = True
    seed: int = 42

    def validate(self):
        if (self.encoder_mode, self.feature_mode, self.edge_mode) != (
            "dynamic_residual_gat", "dynamic", "topk50_weighted"
        ) or not self.use_direct_hpo_support:
            raise ValueError("Only the manuscript lookup-seeded weighted top-50 residual GAT is released")

    def to_dict(self):
        self.validate()
        return asdict(self)

    @classmethod
    def from_dict(cls, value):
        result = cls(**value)
        result.validate()
        return result


def load_experiment_graph(raw_gene_data, graph_inputs: Path, spec: GeneNetContributionSpec):
    spec.validate()
    data = raw_gene_data.clone()
    data.x = torch.zeros((data.x.shape[0], 1), dtype=torch.float32)
    data.edge_index = torch.load(Path(graph_inputs) / "edge_index_topk_50.pt", map_location="cpu").long()
    data.edge_attr = torch.load(Path(graph_inputs) / "edge_weight_topk_50.pt", map_location="cpu").float().reshape(-1, 1)
    return data
