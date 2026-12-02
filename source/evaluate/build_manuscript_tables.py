"""Build manuscript Tables 2-5 and Supplementary Tables S1-S3 from saved ranks."""
from pathlib import Path
import numpy as np
import pandas as pd

KS=(1,5,10,20,50,100)
SEEDS=(42,43,44)

def read(path):return pd.read_csv(path,sep='\t',dtype={'case_id':str})
def rounded(value):return int(np.floor(value+0.5))
def stats(ranks):
    return {'MRR':(1/ranks).fillna(0).mean(),
            **{f'Recall@{k}':ranks.le(k).mean() for k in KS},
            'Median rank':ranks.fillna(21593).median()}

def write(frame,stem):
    frame.to_csv(stem.with_suffix('.tsv'),sep='\t',index=False)
    frame.to_latex(stem.with_suffix('.tex'),index=False,escape=True)

def build(repo:Path,results:Path):
    out=results/'tables';out.mkdir(parents=True,exist_ok=True)
    import json
    spec=json.loads((repo/'models/PGRv2/model_spec.json').read_text())
    cfg=spec['model_kwargs']
    settings=[
        ('Model','Candidate gene pool size',spec['n_genes']),
        ('Model','Indexed HPO terms',spec['n_hpo_terms']),
        ('Model','Common representation dimension',cfg['hidden_dim']),
        ('Gene graph','Final directed edges',spec['n_graph_edges']),
        ('Gene graph','Edge selection','Top-50 incoming edges, restored symmetry'),
        ('Gene graph','Edge confidence','Min-max normalized; used in attention'),
        ('Gene graph','Support projection','Linear 1 -> 256, LeakyReLU'),
        ('Gene graph','GAT layers',cfg['gat_layers']),
        ('Gene graph','GAT heads','4, averaged'),
        ('Gene graph','Self-loops','Enabled'),
        ('Gene graph','Post-aggregation activation','LeakyReLU (slope = 0.01)'),
        ('Gene graph','Attention-logit activation','LeakyReLU (slope = 0.2)'),
        ('Gene graph','Attention dropout',cfg['dropout']),
        ('Gene graph','Residual weight','Trainable; initialized to 0.10'),
        ('Gene graph','Normalization','LayerNorm'),
        ('HPO encoder','HPO embedding dimension',cfg['hidden_dim']),
        ('HPO encoder','Attention network','256 -> 128 -> 1'),
        ('HPO encoder','Attention activation','Tanh, term-wise softmax'),
        ('Scorer','Gene-query feature dimension',1024),
        ('Scorer','MLP dimensions','1024 -> 512 -> 256 -> 1'),
        ('Scorer','Hidden activation','LeakyReLU (slope = 0.01)'),
        ('Scorer','Hidden-layer dropout','0.25, 0.125'),
        ('Scorer','Inference score','Ungated graph-branch score'),
        ('Training','Random seeds','42, 43, 44'),
        ('Training','Optimizer','AdamW'),
        ('Training','Learning rate','0.001'),
        ('Training','Weight decay','0.0001'),
        ('Training','Gradient clipping','Maximum norm 5.0'),
        ('Training','Objective','Query-wise cross-entropy'),
        ('Training','Training score','Direct phenotype support score + gated graph score'),
        ('Training','Initial adaptive gate value',cfg['graph_gate_init']),
        ('Training','Negatives per query',spec['training']['negatives_per_positive']),
        ('Training','Positive-support masking probability',spec['training']['support_mask_probability']),
        ('Training','Rescue-focused query fraction',spec['training']['rescue_fraction']),
        ('Training','Effective query batch size','32, via gradient accumulation'),
        ('Training','Numerical precision','BF16 mixed precision on supported CUDA hardware'),
        ('Training','Maximum epochs',100),
        ('Training','Early-stopping patience','15 epochs'),
        ('Training','Checkpoint selection','Highest validation Recall@50; MRR tie-break')]
    write(pd.DataFrame(settings,columns=['Category','Setting','Value']),out/'table_S1')
    benchmark=[read(results/f'benchmark_277/seed_{s}/per_case_results.tsv').set_index('case_id') for s in SEEDS]
    components=[read(results/f'architecture_ablation/components/seed_{s}/per_case_component_results.tsv').set_index('case_id') for s in SEEDS]
    zero=[read(results/f'architecture_ablation/zero_lookup/seed_{s}/benchmark_277/per_case_results.tsv').set_index('case_id') for s in SEEDS]
    ids=benchmark[0].index
    for f in [*benchmark,*components,*zero]:
        if set(f.index)!=set(ids) or not f.index.is_unique:raise ValueError('Ablation case mismatch')
    rows=[]
    for label,ranks in [('GeneNet only (without seeding)',[f.causal_gene_rank for f in zero]),
                        ('Phenotype–gene evidence only',[f.raw_lookup_rank for f in components]),
                        ('Full PGRanker',[f.causal_gene_rank for f in benchmark])]:
        values=pd.DataFrame([stats(r) for r in ranks]).mean()
        rows.append({'Configuration':label,**values.to_dict()})
    numeric=pd.DataFrame(rows);numeric.to_csv(out/'table_2_numeric.tsv',sep='\t',index=False)
    formatted=numeric.copy();formatted.MRR=formatted.MRR.map(lambda x:f'{x:.4f}')
    for k in KS:formatted[f'Recall@{k}']=formatted[f'Recall@{k}'].map(lambda x:f'{100*x:.2f}%')
    formatted['Median rank']=formatted['Median rank'].map(lambda x:f'{rounded(x):,}')
    write(formatted,out/'table_2')
    means=pd.concat([f.causal_gene_rank for f in benchmark],axis=1).mean(axis=1)
    examples=[('DHX30','PMID29100085_p12'),('TP53','PMID30709875_p7'),('TBC1D23','PMID28823707_p1'),('AHDC1','sample3'),('RAC1','PMID28886345_p4'),('SYNGAP1','sample20'),('MRPS34','PMID28777931_p2'),('KAT6B','sample38'),('DHX30','PMID29100085_p6'),('SAMHD1','PMID30275001'),('ACTG2','sample9'),('RAB11B','PMID29106825_p5'),('CAPN5','PMID29472286'),('MYH10','ColumbiaU_6'),('NAA15','ColumbiaU_26')]
    rows=[]
    for gene,case in examples:
        lookup=int(components[0].loc[case,'raw_lookup_rank']);pgr=rounded(means.loc[case]);change=pgr-lookup
        rows.append({'Causal gene':gene,'Lookup rank':lookup,'PGR rank':f'{pgr} ({change:+d})','Change (rank improv.)':f'{-100*change/lookup:+.1f}%'})
    write(pd.DataFrame(rows[:10]),out/'table_3');write(pd.DataFrame(rows[10:]),out/'table_4')
    cases=read(repo/'data/release/clinical_21/cases.tsv');ids=cases.case_id.tolist();frames=[]
    for s in SEEDS:
        f=read(results/f'clinical_21_case/seed_{s}/causal_gene_ranks.tsv')
        if set(f.case_id)!=set(ids):
            # Historical local outputs precede the release's deidentified 01-21 IDs.
            if f.causal_gene.tolist()!=cases.causal_gene.tolist():raise ValueError('Clinical case ordering mismatch')
            f.case_id=ids
        f=f.set_index('case_id').loc[ids];frames.append(f)
    summary=[];compact=cases[['case_id','causal_gene']].copy()
    compact['nHPO']=cases.hpo_terms.str.split(';').map(len)
    for method in ['PhenGeneRanker','Phen2Gene','CADA','GADO']:
        name='PGRanker' if method=='PhenGeneRanker' else method
        ranks=[f[f'{method}_rank'] for f in frames]
        vals=pd.DataFrame([stats(r) for r in ranks]).mean()
        summary.append({'Method':name,'Median rank':rounded(vals['Median rank']),**{f'Recall@{k}':f'{100*vals[f"Recall@{k}"]:.2f}%' for k in KS}})
        avg=pd.concat(ranks,axis=1).mean(axis=1);rr=pd.concat([(1/r).fillna(0) for r in ranks],axis=1).mean(axis=1)
        compact[f'{name} RR']=rr.to_numpy();compact[f'{name} rank']=avg.to_numpy()
    write(pd.DataFrame(summary),out/'table_5')
    compact.to_csv(out/'table_S3_numeric.tsv',sep='\t',index=False)
    for col in compact:
        if col.endswith(' RR'):compact[col]=compact[col].map(lambda x:f'{x:.4f}')
        elif col.endswith(' rank'):compact[col]=compact[col].map(lambda x:'—' if pd.isna(x) else str(rounded(x)))
    write(compact,out/'table_S3')
    auc=read(results/'phenotype_perturbation/three_seed/case_auc.tsv')
    auc=auc.groupby(['method','experiment','arm'],as_index=False)[['recall_at_10_auc','mrr_auc']].mean()
    table=[]
    for metric in ['recall_at_10_auc','mrr_auc']:
        for experiment,arm,label in [('dropout','removal','Removal'),('noise','addition','Addition'),('noise','substitution','Substitution'),('ancestor','coarsening','Ancestor replacement')]:
            part=auc[(auc.experiment==experiment)&(auc.arm==arm)].set_index('method');row={'Regime':label,'Metric':'Recall@10 AUC (%)' if metric.startswith('recall') else 'MRR AUC'}
            for method in ['GADO','Phen2Gene','CADA','PhenGeneRanker']:
                x=part.loc[method,metric];row['PGRanker' if method=='PhenGeneRanker' else method]=f'{100*x:.2f}' if metric.startswith('recall') else f'{x:.4f}'
            table.append(row)
    write(pd.DataFrame(table),out/'table_S2')
    print(f'Manuscript Tables 2-5 and S1-S3: {out}')
