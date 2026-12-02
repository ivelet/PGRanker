#!/usr/bin/env python3
"""Resumable baseline runner/converter; commands are executed only when invoked."""
from __future__ import annotations
import argparse, csv, json, os, subprocess, sys, time
from pathlib import Path
import pandas as pd
from source.benchmark.comparison import AliasMap, filename, symbol

def convert_table(src, dst, aliases, symbol_columns=("Gene","gene","gene_symbol","Gene Symbol"), score_columns=("Rank","rank","score","Zscore")):
    df=pd.read_csv(src,sep=None,engine="python",dtype=str,keep_default_na=False)
    gene_col=next((c for c in symbol_columns if c in df),None)
    if not gene_col: raise ValueError(f"cannot identify gene-symbol column in {src}: {list(df)}")
    rank_col=next((c for c in ("Rank","rank") if c in df),None)
    if rank_col:
        df["_order"]=pd.to_numeric(df[rank_col],errors="raise"); df=df.sort_values("_order",kind="stable")
    elif "Zscore" in df: df["_order"]=pd.to_numeric(df.Zscore,errors="raise"); df=df.sort_values("_order",ascending=False,kind="stable")
    elif "score" in df: df["_order"]=pd.to_numeric(df.score,errors="raise"); df=df.sort_values("_order",ascending=False,kind="stable")
    genes=[]; seen=set()
    for raw in df[gene_col]:
        gene,_,_=aliases.resolve(raw)
        if gene and gene not in seen:
            seen.add(gene); genes.append(gene)
    dst.parent.mkdir(parents=True,exist_ok=True)
    # Publish rankings atomically.  If a process is killed while writing, the
    # final path remains absent (or retains its prior complete value), so a
    # resumed runner never mistakes a truncated non-empty file for completion.
    temporary = dst.with_name(f".{dst.name}.{os.getpid()}.tmp")
    temporary.write_text("\n".join(genes) + ("\n" if genes else ""))
    temporary.replace(dst)
    return len(genes)

def main():
    p=argparse.ArgumentParser(); p.add_argument("--method",choices=["Phen2Gene","GADO","CADA"],required=True)
    p.add_argument("--manifest",required=True); p.add_argument("--cases-hpo",required=True); p.add_argument("--work",required=True); p.add_argument("--rankings",required=True); p.add_argument("--hgnc")
    p.add_argument("--phen2gene-dir"); p.add_argument("--h2gkb"); p.add_argument("--gado-jar"); p.add_argument("--gado-resources"); p.add_argument("--cada-dir"); p.add_argument("--cada-command",help="Command template with {hpo_file} and {output}; required because CADA releases expose different entry points")
    p.add_argument("--force",action="store_true"); args=p.parse_args()
    cases=pd.read_csv(args.manifest,sep="\t",dtype=str); aliases=AliasMap(args.hgnc); work=Path(args.work); rankings=Path(args.rankings)/args.method
    work.mkdir(parents=True,exist_ok=True); rankings.mkdir(parents=True,exist_ok=True); status=[]
    total=len(cases); run_started=time.time(); completed=failed=skipped=0
    print(f"[{args.method}] Starting {total} cases; work={work}", flush=True)
    for index,row in enumerate(cases.to_dict("records"),1):
        cid=row["case_id"]; final=rankings/filename(cid)
        if final.exists() and final.stat().st_size and not args.force:
            status.append({"case_id":cid,"status":"validated_existing"})
            skipped += 1
            print(f"[{args.method}] {index}/{total} SKIP {cid} (validated output exists)", flush=True)
            continue
        case_file=Path(args.cases_hpo)/row["case_file"]; raw=work/row["case_file"]
        if args.method=="Phen2Gene":
            if not args.phen2gene_dir or not args.h2gkb: p.error("Phen2Gene requires --phen2gene-dir and --h2gkb")
            outdir=work/(row["case_file"]+".out"); cmd=[sys.executable,str(Path(args.phen2gene_dir)/"phen2gene.py"),"-f",str(case_file),"-d",args.h2gkb,"-out",str(outdir),"-n","ranking"]
            outdir.mkdir(parents=True, exist_ok=True)
            expected=outdir/"ranking.associated_gene_list"
        elif args.method=="GADO":
            if not args.gado_jar or not args.gado_resources: p.error("GADO requires --gado-jar and --gado-resources")
            # GADO is a cohort-oriented two-stage tool; use python -m source.benchmark.run_gado instead.
            raise SystemExit("Use python -m source.benchmark.run_gado, then invoke this script's converter after adapting to the installed release schema.")
        else:
            if not args.cada_command: p.error("CADA requires the release-specific --cada-command template")
            cmd=["bash","-lc",args.cada_command.format(hpo_file=str(case_file),output=str(raw))]; expected=raw
        print(f"[{args.method}] {index}/{total} RUN  {cid}", flush=True)
        started=time.time(); cp=subprocess.run(cmd,text=True,capture_output=True); elapsed=time.time()-started
        item={"case_id":cid,"command":json.dumps(cmd),"exit_code":cp.returncode,"runtime_seconds":elapsed,"output":str(expected)}
        try:
            if cp.returncode: raise RuntimeError(cp.stderr[-1000:])
            item["n_genes"]=convert_table(expected,final,aliases); item["status"]="converted"; completed += 1
            print(f"[{args.method}] {index}/{total} OK   {cid}: {item['n_genes']} genes in {elapsed:.1f}s", flush=True)
        except Exception as e:
            item["status"]="failed"; item["error"]=str(e); failed += 1
            print(f"[{args.method}] {index}/{total} FAIL {cid} after {elapsed:.1f}s: {e}", flush=True)
        status.append(item)
        pd.DataFrame(status).to_csv(work/"run_manifest.tsv",sep="\t",index=False)
    pd.DataFrame(status).to_csv(work/"run_manifest.tsv",sep="\t",index=False)
    print(f"[{args.method}] Finished in {(time.time()-run_started)/60:.1f} min: converted={completed}, skipped={skipped}, failed={failed}", flush=True)
if __name__=="__main__": main()
