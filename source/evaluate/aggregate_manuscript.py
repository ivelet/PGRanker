"""Seed aggregation for the released manuscript analyses."""
from pathlib import Path

def benchmark(repo: Path, results: Path, plots: Path):
    from pathlib import Path
    import json, sys
    import numpy as np
    import pandas as pd
    from scipy.stats import wilcoxon

    root = repo
    src = results / "benchmark_277"
    out = src / "comparison"
    figdir = plots / "benchmark_277"
    out.mkdir(parents=True, exist_ok=True); figdir.mkdir(parents=True, exist_ok=True)
    seeds = (42, 43, 44); ks = tuple(range(1, 101)); report_ks = (1,5,10,20,50,100)
    old = pd.read_csv(root/"data/release/baselines/benchmark_277.tsv", sep="\t", dtype={"case_id":str})
    baselines = old[old.method.isin(["GADO","Phen2Gene","CADA"])].copy()
    case_order = baselines.loc[baselines.method.eq("GADO"), "case_id"].tolist()
    frames=[]
    for seed in seeds:
        p=pd.read_csv(src/f"seed_{seed}/per_case_results.tsv",sep="\t",dtype={"case_id":str})
        if set(p.case_id)!=set(case_order) or p.case_id.duplicated().any():
            raise ValueError(f"Benchmark case mismatch for seed {seed}")
        p=p.rename(columns={"causal_gene_rank":"causal_rank","causal_gene":"causal_gene_normalized","evaluation_status":"status"})
        p["method"]="PhenGeneRanker"; p["model_seed"]=seed
        frames.append(p)
    pgr=pd.concat(frames,ignore_index=True)
    baselines["model_seed"]="frozen"
    pd.concat([baselines,pgr],ignore_index=True).to_csv(out/"per_case_metrics_by_seed.tsv",sep="\t",index=False)

    def metric(frame, method, seed):
        rank=pd.to_numeric(frame.causal_rank,errors="coerce")
        row={"method":method,"model_seed":seed,"n_cases":len(frame),"n_ranked":int(rank.notna().sum()),
             "n_missed":int(rank.isna().sum()),"mrr":pd.to_numeric(frame.reciprocal_rank).mean(),
             "median_rank_fixed":rank.fillna(21593).median()}
        for k in report_ks: row[f"recall_at_{k}"]=pd.to_numeric(frame[f"hit_at_{k}"]).mean()
        return row

    rows=[]
    for method,g in baselines.groupby("method",sort=False): rows.append(metric(g,method,"frozen"))
    for seed,g in pgr.groupby("model_seed",sort=True): rows.append(metric(g,"PhenGeneRanker",seed))
    by_seed=pd.DataFrame(rows); by_seed.to_csv(out/"benchmark_277_metrics_by_seed.tsv",sep="\t",index=False)
    numeric=[]
    for method in ["GADO","Phen2Gene","CADA","PhenGeneRanker"]:
        g=by_seed[by_seed.method.eq(method)]
        row={"method":method}
        for col in ["n_cases","n_ranked","n_missed","mrr","median_rank_fixed",*[f"recall_at_{k}" for k in report_ks]]:
            row[f"{col}_mean"]=g[col].mean(); row[f"{col}_std"]=g[col].std(ddof=1) if len(g)>1 else 0.0
        numeric.append(row)
    numeric=pd.DataFrame(numeric); numeric.to_csv(out/"benchmark_277_performance_three_seed_numeric.tsv",sep="\t",index=False)

    keys=["case_id"]
    value=["causal_rank","reciprocal_rank",*[f"hit_at_{k}" for k in ks]]
    avg=pgr.groupby(keys,as_index=False)[value].mean()
    avg=avg.rename(columns={c:f"{c}_mean" for c in value})
    avg["causal_rank_rounded_for_display"]=np.floor(avg.causal_rank_mean+0.5).astype("Int64")
    avg.to_csv(out/"pgrv2_per_case_three_seed.tsv",sep="\t",index=False)

    def holm(values):
        order=np.argsort(values); adjusted=np.ones(len(values)); running=0
        for pos,idx in enumerate(order):
            running=max(running,min(1,(len(values)-pos)*values[idx])); adjusted[idx]=running
        return adjusted
    comparisons=[]; raw=[]
    pgr_rr=avg.set_index("case_id").loc[case_order,"reciprocal_rank_mean"].to_numpy(float)
    for method in ["GADO","Phen2Gene","CADA"]:
        b=baselines[baselines.method.eq(method)].set_index("case_id").loc[case_order]
        brr=pd.to_numeric(b.reciprocal_rank).to_numpy(float); delta=pgr_rr-brr
        p=1.0 if np.all(delta==0) else float(wilcoxon(delta,alternative="greater",zero_method="pratt").pvalue)
        raw.append(p); comparisons.append({"baseline":method,"reference":"PhenGeneRanker (three-seed mean RR)",
            "p_raw":p,"baseline_wins":int((brr>pgr_rr).sum()),"ties":int((brr==pgr_rr).sum()),
            "baseline_losses":int((brr<pgr_rr).sum()),"mean_rr_difference_pgr_minus_baseline":delta.mean()})
    for row,p in zip(comparisons,holm(raw)): row["p_holm"]=p
    pd.DataFrame(comparisons).to_csv(out/"benchmark_277_significance.tsv",sep="\t",index=False)

    curve=[]
    for method in ["GADO","Phen2Gene","CADA"]:
        g=baselines[baselines.method.eq(method)]
        rank=pd.to_numeric(g.causal_rank,errors="coerce")
        for k in ks: curve.append({"method":method,"k":k,"recall_mean":float(rank.le(k).mean()),"recall_std":0.0})
    for k in ks:
        vals=[pd.to_numeric(pgr[pgr.model_seed.eq(s)].causal_rank,errors="coerce").le(k).mean() for s in seeds]
        curve.append({"method":"PhenGeneRanker","k":k,"recall_mean":np.mean(vals),"recall_std":np.std(vals,ddof=1)})
    curve=pd.DataFrame(curve); curve.to_csv(figdir/"benchmark_277_recall_at_k_values.tsv",sep="\t",index=False)
    (out/"aggregation_metadata.json").write_text(json.dumps({"model":"PGRv2","seeds":seeds,"seed_aggregation":"mean of seed-level metrics; std uses ddof=1","baseline_source":"data/release/baselines/benchmark_277.tsv"},indent=2)+"\n")
    print(f"Benchmark outputs: {out}")

def perturbation(repo: Path, results: Path):
    from pathlib import Path
    import sys
    import numpy as np
    import pandas as pd

    root=repo; base=results/"phenotype_perturbation"; out=base/"three_seed"
    out.mkdir(parents=True,exist_ok=True); seeds=(42,43,44)
    frames=[]; summaries=[]
    for seed in seeds:
        a=base/f"seed_{seed}/analysis"
        f=pd.read_csv(a/"per_case_condition_metrics.tsv",sep="\t"); f["model_seed"]=seed; frames.append(f)
        s=pd.read_csv(a/"condition_summary.tsv",sep="\t"); s["model_seed"]=seed; summaries.append(s)
    pd.concat(summaries,ignore_index=True).to_csv(out/"condition_summary_by_seed.tsv",sep="\t",index=False)
    all_data=pd.concat(frames,ignore_index=True)
    keys=["method","experiment","arm","condition","severity","source_case_id"]
    numeric=[c for c in all_data.select_dtypes(include=np.number).columns if c not in {"model_seed","severity"}]
    pgr=all_data[all_data.method.eq("PhenGeneRanker")].groupby(keys,as_index=False)[numeric].mean()
    baseline=all_data[all_data.model_seed.eq(42)&~all_data.method.eq("PhenGeneRanker")].drop(columns="model_seed")
    combined=pd.concat([baseline,pgr],ignore_index=True).sort_values(keys)
    combined.to_csv(out/"per_case_condition_metrics.tsv",sep="\t",index=False)
    group=["method","experiment","arm","condition","severity"]
    agg={"n_cases":("source_case_id","nunique"),"n_perturbation_repeats":("n_perturbation_repeats","max"),
         "mean_actual_severity":("mean_actual_severity","mean"),"ranked_fraction":("ranked_fraction","mean"),
         "mrr":("reciprocal_rank","mean"),"mrr_change_from_full":("mrr_change_from_full","mean"),
         "recall_at_10_change_from_full":("recall_at_10_change_from_full","mean")}
    summary=combined.groupby(group,as_index=False).agg(**agg)
    hit_columns=[f"hit_at_{k}" for k in range(1,101)]
    hit_summary=combined.groupby(group,as_index=False)[hit_columns].mean().rename(
        columns={f"hit_at_{k}":f"recall_at_{k}" for k in range(1,101)})
    summary=summary.merge(hit_summary,on=group,validate="one_to_one").sort_values(
        ["experiment","arm","method","severity"])
    summary["recall_at_10_change_from_full_pp"]=100*summary.recall_at_10_change_from_full
    summary.to_csv(out/"condition_summary.tsv",sep="\t",index=False)
    auc=[]
    for (method,experiment,arm,case),g in combined.groupby(["method","experiment","arm","source_case_id"]):
        g=g.sort_values("severity"); x=g.severity.to_numpy(float); x=(x-x[0])/(x[-1]-x[0])
        auc.append({"method":method,"experiment":experiment,"arm":arm,"source_case_id":case,
                    "recall_at_10_auc":np.trapz(g.hit_at_10.to_numpy(float),x),"mrr_auc":np.trapz(g.reciprocal_rank.to_numpy(float),x)})
    auc=pd.DataFrame(auc); auc.to_csv(out/"case_auc.tsv",sep="\t",index=False)
    res=auc.groupby(["method","experiment","arm"],as_index=False).agg(n_cases=("source_case_id","nunique"),recall_at_10_auc=("recall_at_10_auc","mean"),mrr_auc=("mrr_auc","mean"))
    res.to_csv(out/"resilience_summary.tsv",sep="\t",index=False)
    print(f"Perturbation outputs: {out}")
