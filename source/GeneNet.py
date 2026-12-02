"""Load PGRanker's frozen gene ordering and HumanNet edges.

The historical class name is retained for input/checkpoint compatibility.
PGRanker initializes nodes from patient support, so legacy HPO/pathway node
features and the old disease-network model are not loaded or required.
"""
from pathlib import Path
import os
import pandas as pd
import torch
from torch_geometric.data import Data


class GeneNet:
    def __init__(self, cfg, experiment_dir, **kwargs):
        self.processed_dir = Path(experiment_dir) / "gene_net" / "processed"
        seed = int(cfg.get("train", {}).get("seed", 42))
        os.environ["PYTHONHASHSEED"] = str(seed)
        os.environ["CUBLAS_WORKSPACE_CONFIG"] = ":16:8"
        torch.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
        self.mapping = self.load_node_index_mapping()
        if sorted(self.mapping.values()) != list(range(len(self.mapping))):
            raise ValueError("Frozen gene indices must be unique and contiguous")
        edges, weights = torch.load(self.processed_dir / "edges.pt", map_location="cpu")
        self.data = Data(x=torch.zeros((len(self.mapping), 1), dtype=torch.float32),
                         edge_index=edges, edge_attr=weights)

    def load_node_index_mapping(self):
        frame = pd.read_csv(self.processed_dir / "gene_id_index_mapping.tsv", sep="\t")
        if frame.iloc[:, 0].duplicated().any():
            raise ValueError("Duplicate Entrez IDs in frozen mapping")
        return dict(zip(frame.iloc[:, 0].astype(int), frame.iloc[:, 1].astype(int)))

    def __getitem__(self, index):
        if index != 0:
            raise IndexError(index)
        return self.data.clone()

    def __len__(self):
        return 1
