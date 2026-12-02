"""Release-only PGRanker reproduction: saved results, inference, and training."""
from __future__ import annotations
import argparse
import gzip
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys

REPO=Path(__file__).resolve().parents[1]
DATA=REPO/'data/release'
RUNTIME=REPO/'data/runtime/PGRanker'
SEEDS=(42,43,44)

def run(module,*args):
    subprocess.run([sys.executable,'-m',module,*map(str,args)],cwd=REPO,check=True)

def restore(out):
    count=0
    for source in sorted((DATA/'predictions').rglob('*.gz')):
        target=out/source.relative_to(DATA/'predictions').with_suffix('')
        if target.exists():continue
        target.parent.mkdir(parents=True,exist_ok=True)
        with gzip.open(source,'rb') as src,target.open('wb') as dst:shutil.copyfileobj(src,dst)
        count+=1
    print(f'Restored {count} missing prediction/analysis files to {out}; existing files preserved')

def check(runtime=False, require_checkpoints=True):
    manifest=json.loads((DATA/'manifest.json').read_text())
    for item in manifest['files']:
        p=DATA/item['path']
        if not p.is_file() or hashlib.sha256(p.read_bytes()).hexdigest()!=item['sha256']:
            raise ValueError(f'Missing or changed release input: {p}')
    print(f'Verified {len(manifest["files"])} release data files')
    if runtime:
        required=[RUNTIME/'base/config.yml',RUNTIME/'base/gene_net/processed/edges.pt',
                  RUNTIME/'lookup/hpo_gene_lookup.npz',RUNTIME/'graph_inputs/edge_index_topk_50.pt',
                  RUNTIME/'graph_inputs/edge_weight_topk_50.pt']
        import csv
        for row in (csv.DictReader((REPO/'models/registry.tsv').open(),delimiter='\t') if require_checkpoints else []):
            p=REPO/row['checkpoint'];required.append(p)
            if p.is_file() and hashlib.sha256(p.read_bytes()).hexdigest()!=row['sha256']:
                raise ValueError(f'Checkpoint hash mismatch: {p}')
        missing=[str(p) for p in required if not p.is_file()]
        if missing:raise FileNotFoundError('Runtime bundle is required for inference/training:\n'+'\n'.join(missing))
        runtime_manifest=json.loads((REPO/'models/PGRv2/runtime_manifest.json').read_text())
        for item in runtime_manifest['files']:
            if not require_checkpoints and item['path'].startswith('models/'):
                continue
            path=REPO/item['path']
            if not path.is_file() or hashlib.sha256(path.read_bytes()).hexdigest()!=item['sha256']:
                raise ValueError(f'Missing or changed frozen runtime resource: {path}')
        print('Verified canonical checkpoints and all frozen runtime resource hashes')

def aggregate(out,plots):
    from source.evaluate.aggregate_manuscript import benchmark,perturbation
    from source.evaluate.build_manuscript_tables import build
    from source.plot.build_manuscript_table1 import build as table1
    from source.plot.plot_pgrv2_benchmark import draw_combined,recall_values
    from source.perturbation.plot_publication import draw_main,trajectory_data,calculate_case_auc
    import pandas as pd
    benchmark(REPO,out,plots)
    table1(out/'benchmark_277',DATA/'baselines/benchmark_277.tsv',out/'benchmark_277/comparison')
    metrics=pd.read_csv(out/'benchmark_277/comparison/benchmark_277_performance_three_seed_numeric.tsv',sep='\t')
    cases=pd.read_csv(out/'benchmark_277/comparison/per_case_metrics_by_seed.tsv',sep='\t',dtype={'case_id':str,'model_seed':str})
    (plots/'benchmark_277').mkdir(parents=True,exist_ok=True)
    draw_combined(metrics,recall_values(cases),plots/'benchmark_277',['svg','pdf','eps'],300)
    perturbation(REPO,out)
    base=out/'phenotype_perturbation/three_seed'
    summary=pd.read_csv(base/'condition_summary.tsv',sep='\t')
    per_case=pd.read_csv(base/'per_case_condition_metrics.tsv',sep='\t')
    auc=calculate_case_auc(per_case)
    means=auc.groupby(['method','experiment','arm'],as_index=False)[['recall_at_10_auc','mrr_auc']].mean()
    comparisons=[]
    for (experiment,arm),group in means.groupby(['experiment','arm']):
        group=group.set_index('method')
        for baseline in ['CADA','Phen2Gene','GADO']:
            comparisons.append({'metric':'recall_at_10_auc','experiment':experiment,'arm':arm,
                'baseline':baseline,'mean_auc_pgr':group.loc['PhenGeneRanker','recall_at_10_auc'],
                'mean_auc_baseline':group.loc[baseline,'recall_at_10_auc']})
    destination=plots/'phenotype_perturbation';destination.mkdir(parents=True,exist_ok=True)
    trajectory=trajectory_data(summary)
    trajectory.to_csv(destination/'phenotype_perturbation_trajectory_values.tsv',sep='\t',index=False)
    draw_main(trajectory,pd.DataFrame(comparisons),destination/'phenotype_perturbation_main',['svg','pdf','eps'],300)
    build(REPO,out)
    print('Figures 2-3 and Tables 1-5/S1-S3 rebuilt from saved predictions; no model inference or training')

def predict(seed,cases,dest,zero=False,components=False,model_root=None):
    dest=Path(dest)
    completion='per_case_component_results.tsv' if components else 'per_case_results.tsv'
    if (dest/completion).exists():print(f'SKIP completed inference: {dest}');return
    if dest.exists() and any(dest.iterdir()):raise FileExistsError(f'Partial output: {dest}')
    model_root=model_root or REPO/'models/PGRv2'
    args=[model_root/f'seed_{seed}','--base-experiment',RUNTIME/'base','--graph-inputs',RUNTIME/'graph_inputs',
          '--cases',cases,'--hgnc',REPO/'external/benchmark_tools/hgnc_complete_set.txt','--output-dir',dest,'--metrics-only']
    if components:args+=['--component-ablation']
    else:args+=['--final-score-mode','graph','--graph-input-support','zero' if zero else 'lookup']
    run('source.rank.predict_genenet_contribution',*args)

def infer_stage(stage,out,seeds,model_root=None):
    check(runtime=True)
    for seed in seeds:
        if stage=='benchmark':predict(seed,DATA/'benchmark_277/cases_281.tsv',out/f'benchmark_277/seed_{seed}',model_root=model_root)
        elif stage=='ablation':
            predict(seed,DATA/'benchmark_277/cases_281.tsv',out/f'architecture_ablation/components/seed_{seed}',components=True,model_root=model_root)
            predict(seed,DATA/'benchmark_277/cases_281.tsv',out/f'architecture_ablation/zero_lookup/seed_{seed}/benchmark_277',zero=True,model_root=model_root)
        elif stage=='perturbation':
            manifest=out/'inputs/query_manifest.tsv'
            if not manifest.exists():
                manifest.parent.mkdir(parents=True,exist_ok=True)
                with gzip.open(DATA/'perturbations/query_manifest.tsv.gz','rb') as src,manifest.open('wb') as dst:shutil.copyfileobj(src,dst)
            inference=out/f'phenotype_perturbation/seed_{seed}/inference'
            predict(seed,manifest,inference,model_root=model_root)
            analysis=out/f'phenotype_perturbation/seed_{seed}/analysis'
            args=['--manifest',manifest,'--rankings',out/'unused_baseline_rankings','--out',analysis,
                  '--hgnc',REPO/'external/benchmark_tools/hgnc_complete_set.txt',
                  '--method-metrics',f'PhenGeneRanker={inference}/per_case_results.tsv']
            for method in ['CADA','GADO','Phen2Gene']:args+=['--method-metrics',f'{method}={DATA}/baselines/perturbations/{method}.tsv.gz']
            run('source.perturbation.evaluate',*args)
        elif stage=='clinical':
            inference=out/f'clinical_21_case/seed_{seed}/inference'
            predict(seed,DATA/'clinical_21/cases.tsv',inference,model_root=model_root)
            import pandas as pd
            f=pd.read_csv(inference/'per_case_results.tsv',sep='\t',dtype={'case_id':str})
            baseline=pd.read_csv(DATA/'baselines/clinical_21.tsv',sep='\t',dtype={'case_id':str})
            merged=f[['case_id','causal_gene','causal_gene_rank']].rename(columns={'causal_gene_rank':'PhenGeneRanker_rank'}).merge(baseline,on='case_id',validate='one_to_one')
            if len(merged)!=21:raise ValueError('Clinical case mismatch')
            merged.to_csv(out/f'clinical_21_case/seed_{seed}/causal_gene_ranks.tsv',sep='\t',index=False)

def train(seed,model_root):
    check(runtime=True,require_checkpoints=False)
    dest=model_root/f'seed_{seed}'
    if dest.exists() and any(dest.iterdir()):raise FileExistsError(f'Refusing to overwrite training run: {dest}')
    dest.mkdir(parents=True);shutil.copy2(REPO/'models/PGRv2/provenance/pgranker_config.yml',dest/'config.yml')
    (dest/'data').mkdir();(dest/'data/processed').symlink_to(os.path.relpath(RUNTIME/'lookup',dest/'data'),target_is_directory=True)
    run('source.train.train_genenet_contribution',dest,'--base-experiment',RUNTIME/'base','--graph-inputs',RUNTIME/'graph_inputs',
        '--condition','candidate_authentic','--encoder-mode','dynamic_residual_gat','--feature-mode','dynamic',
        '--edge-mode','topk50_weighted','--seed',seed,'--gat-layers',1,'--gat-residual','--gat-use-edge-attr',
        '--fusion-mode','residual_adaptive','--negative-mode','mixed_hard','--support-mask-probability',.2,'--rescue-fraction',.5,
        '--residual-beta-init',.1,'--graph-gate-init',.05,'--final-score-mode','full','--graph-input-support','lookup')

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('action',choices=['check','restore','reproduce','aggregate','benchmark','ablation','perturbation','clinical','all','train','prepare'])
    p.add_argument('--results',type=Path,default=REPO/'results/release/PGRanker')
    p.add_argument('--plots',type=Path,default=REPO/'plots/manuscript/PGRv2')
    p.add_argument('--seed',type=int,choices=SEEDS)
    p.add_argument('--model-root',type=Path)
    p.add_argument('--runtime',action='store_true',help='Also require and verify the external runtime bundle')
    args=p.parse_args();os.chdir(REPO)
    if args.action=='check':check(args.runtime)
    elif args.action=='restore':check();restore(args.results)
    elif args.action=='reproduce':check();restore(args.results);aggregate(args.results,args.plots)
    elif args.action=='aggregate':aggregate(args.results,args.plots)
    elif args.action=='train':
        if args.seed is None:p.error('train requires --seed')
        train(args.seed,args.model_root or REPO/'models/retrained')
    elif args.action=='prepare':
        check()
        destination=args.results/'prepared'
        base=destination/'base'
        (base/'gene_net/processed').mkdir(parents=True,exist_ok=True)
        shutil.copy2(DATA/'gene_id_index_mapping.tsv',base/'gene_net/processed/gene_id_index_mapping.tsv')
        shutil.copytree(DATA/'training_splits',base/'classification_eval',dirs_exist_ok=True)
        (base/'config.yml').write_text('train:\n  seed: 42\n')
        run('source.preprocess.build_gene_edges','--human-net',RUNTIME/'resources/HumanNet-XC-V3.tsv',
            '--mapping',DATA/'gene_id_index_mapping.tsv','--out',base/'gene_net/processed/edges.pt')
        run('source.preprocess.prepare_genenet_contribution','--base-experiment',base,'--output-dir',destination/'graph_inputs')
        run('source.preprocess.build_hpo_gene_lookup',destination/'lookup','--base-experiment',base,
            '--hpoa',RUNTIME/'resources/phenotype.hpoa','--phenotype-to-genes',RUNTIME/'resources/phenotype_to_genes.txt')
    else:
        stages=['benchmark','ablation','perturbation','clinical'] if args.action=='all' else [args.action]
        for stage in stages:infer_stage(stage,args.results,(args.seed,) if args.seed else SEEDS,args.model_root)
        if args.action=='all':aggregate(args.results,args.plots)

if __name__=='__main__':main()
