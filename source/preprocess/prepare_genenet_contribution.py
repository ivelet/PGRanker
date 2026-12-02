#!/usr/bin/env python3
"""Prepare only PGRanker's symmetric confidence-weighted top-50 graph."""
import argparse
import json
from pathlib import Path
import numpy as np
import torch
import yaml
import hashlib
from box import Box
from torch_geometric.utils import coalesce
from source.GeneNet import GeneNet

def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()

def bidirectional_topk(
    edge_index: torch.Tensor,
    edge_weight: torch.Tensor,
    k: int,
    n_nodes: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Keep each target's strongest k incoming edges, then restore symmetry."""
    source = edge_index[0].cpu().numpy()
    target = edge_index[1].cpu().numpy()
    weight = edge_weight.cpu().numpy()
    order = np.lexsort((source, -weight, target))
    sorted_target = target[order]
    positions = np.arange(len(order), dtype=np.int64)
    starts = np.where(
        np.r_[True, sorted_target[1:] != sorted_target[:-1]], positions, 0
    )
    starts = np.maximum.accumulate(starts)
    keep = order[(positions - starts) < int(k)]
    selected_edges = edge_index[:, torch.from_numpy(keep)]
    selected_weights = edge_weight[torch.from_numpy(keep)]
    symmetric_edges = torch.cat([selected_edges, selected_edges.flip(0)], dim=1)
    symmetric_weights = torch.cat([selected_weights, selected_weights], dim=0)
    return coalesce(
        symmetric_edges,
        symmetric_weights,
        num_nodes=n_nodes,
        reduce="max",
    )

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--base-experiment',type=Path,required=True)
    p.add_argument('--output-dir',type=Path,required=True)
    args=p.parse_args()
    if args.output_dir.exists() and any(args.output_dir.iterdir()):
        raise FileExistsError(f'Refusing to overwrite {args.output_dir}')
    cfg=Box(yaml.safe_load((args.base_experiment/'config.yml').read_text()))
    dataset=GeneNet(cfg=cfg,experiment_dir=args.base_experiment);data=dataset[0]
    n_genes=len(dataset.load_node_index_mapping())
    directed=data.edge_index.cpu().long();weights=data.edge_attr.cpu().float().reshape(-1)
    symmetric,confidence=coalesce(torch.cat([directed,directed.flip(0)],dim=1),
        torch.cat([weights,weights]),num_nodes=n_genes,reduce='max')
    spread=confidence.max()-confidence.min()
    normalized=(confidence-confidence.min())/spread if float(spread)>0 else torch.ones_like(confidence)
    topk,topk_weight=bidirectional_topk(symmetric,normalized,50,n_genes)
    args.output_dir.mkdir(parents=True,exist_ok=True)
    tensors={'edge_index_symmetrized.pt':symmetric,'edge_weight_symmetrized.pt':normalized,
             'edge_index_topk_50.pt':topk,'edge_weight_topk_50.pt':topk_weight}
    for name,value in tensors.items():torch.save(value,args.output_dir/name)
    manifest={'n_genes':n_genes,'topk':50,'symmetrized_message_passing_edges':symmetric.shape[1],
      'topk_graphs':{'50':{'n_edges':topk.shape[1], 'edge_path':'edge_index_topk_50.pt',
      'weight_path':'edge_weight_topk_50.pt'}},
      'files':{name:sha256(args.output_dir/name) for name in tensors}}
    (args.output_dir/'manifest.json').write_text(json.dumps(manifest,indent=2)+'\n')
    print(f'Prepared PGRanker graph inputs in {args.output_dir}')

if __name__=='__main__':main()
