"""Rebuild frozen-order PGRanker source edges from the HumanNet-XC text file."""
import argparse
from pathlib import Path
import pandas as pd
import torch


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--human-net',type=Path,required=True)
    p.add_argument('--mapping',type=Path,required=True)
    p.add_argument('--out',type=Path,required=True)
    args=p.parse_args()
    if args.out.exists():raise FileExistsError(args.out)
    frame=pd.read_csv(args.mapping,sep='\t')
    mapping=dict(zip(frame.iloc[:,0].astype(int),frame.iloc[:,1].astype(int)))
    source,target,weight=[],[],[]
    with args.human_net.open() as handle:
        for line in handle:
            if line.startswith('#') or not line.strip():continue
            a,b,w=line.split()
            source.append(mapping[int(a)]);target.append(mapping[int(b)]);weight.append(float(w))
    edges=torch.tensor([source,target],dtype=torch.long)
    confidence=torch.tensor(weight,dtype=torch.float32).reshape(-1,1)
    args.out.parent.mkdir(parents=True,exist_ok=True)
    torch.save((edges,confidence),args.out)
    print(f'Rebuilt {len(weight)} HumanNet source edges: {args.out}')

if __name__=='__main__':main()
