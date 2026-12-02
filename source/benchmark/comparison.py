#!/usr/bin/env python3
"""Prepare and evaluate the fixed PhenGeneRanker case benchmark.

This module intentionally has no network or model dependencies.  Tool runners write
the canonical ``rankings/<method>/<case_id>.txt`` files consumed here.
"""
from __future__ import annotations

import argparse, json, re, shutil, tempfile, time
from collections import Counter, defaultdict
from pathlib import Path
from urllib.parse import quote

import numpy as np
import pandas as pd
from scipy.stats import wilcoxon
from source.evaluation_cutoffs import RECALL_KS

KS = RECALL_KS
HPO_RE = re.compile(r"^HP:\d{7}$")


def symbol(value): return str(value or "").strip().upper()


class AliasMap:
    """Conservative HGNC current/previous/alias symbol resolver."""
    def __init__(self, hgnc=None):
        self.targets = defaultdict(set)
        self.cache = {}
        if hgnc:
            df = pd.read_csv(hgnc, sep="\t", dtype=str, keep_default_na=False)
            required = {"symbol", "alias_symbol", "prev_symbol"}
            if not required <= set(df.columns):
                raise ValueError(f"HGNC file lacks {sorted(required-set(df.columns))}")
            rows = df.to_dict("records")
            current_symbols = {symbol(row["symbol"]) for row in rows if symbol(row["symbol"])}
            # An official current symbol always resolves to itself, even if the same
            # text appears as an alias on another HGNC record.
            for current in current_symbols:
                self.targets[current].add(current)
            for row in rows:
                current = symbol(row["symbol"])
                if current:
                    for field in ("alias_symbol", "prev_symbol"):
                        for old in str(row[field]).split("|"):
                            old = symbol(old)
                            if old and old not in current_symbols:
                                self.targets[old].add(current)

    def resolve(self, value):
        raw = symbol(value)
        cached = self.cache.get(raw)
        if cached is not None:
            return cached
        hits = self.targets.get(raw, set())
        if not raw: result = ("", "unmapped", "blank")
        elif not hits: result = (raw, "unchanged", "normalization_only")
        elif len(hits) > 1: result = ("", "ambiguous", "HGNC")
        else:
            resolved = next(iter(hits))
            result = (resolved, "unchanged" if resolved == raw else "resolved", "HGNC")
        self.cache[raw] = result
        return result


def filename(case_id):
    """Reversible, slash-safe UTF-8 percent encoding."""
    return quote(case_id, safe="-._~") + ".txt"


def load_cases(path, aliases=None):
    aliases = aliases or AliasMap()
    df = pd.read_csv(path, sep="\t", dtype=str, keep_default_na=False)
    needed = {"cohort", "case_id", "causal_gene", "hpo_terms"}
    if not needed <= set(df): raise ValueError(f"cases lack {sorted(needed-set(df))}")
    if df.case_id.duplicated().any(): raise ValueError("case_id values must be unique")
    rows, excluded, audit = [], [], []
    for source_row, row in enumerate(df.to_dict("records"), 1):
        terms, bad = [], []
        for term in str(row["hpo_terms"]).split(";"):
            term = term.strip()
            if not term: continue
            (terms if HPO_RE.fullmatch(term) else bad).append(term)
        terms = list(dict.fromkeys(terms))
        if not terms:
            excluded.append({"case_id": row["case_id"], "reason": "no_valid_hpo_terms"}); continue
        causal, status, source = aliases.resolve(row["causal_gene"])
        if not causal: causal = symbol(row["causal_gene"])
        audit.append({"case_id":row["case_id"],"method":"truth","original":row["causal_gene"],
                      "normalized":causal,"status":status,"mapping_source":source})
        rows.append({"source_row":source_row,"cohort":row["cohort"],"case_id":row["case_id"],
                     "causal_gene_original":row["causal_gene"],"causal_gene_normalized":causal,
                     "n_hpo":len(terms),"hpo_terms":";".join(terms),
                     "invalid_hpo_terms":";".join(bad),"case_file":filename(row["case_id"])})
    return pd.DataFrame(rows), pd.DataFrame(excluded), pd.DataFrame(audit)


def atomic_dir(target, writer):
    target = Path(target); target.parent.mkdir(parents=True, exist_ok=True)
    tmp = Path(tempfile.mkdtemp(prefix=target.name+".", dir=target.parent))
    try:
        writer(tmp)
        if target.exists(): shutil.rmtree(target)
        tmp.replace(target)
    except Exception:
        shutil.rmtree(tmp, ignore_errors=True); raise


def prepare(args):
    print(f"[prepare] Reading cases from {args.cases}", flush=True)
    aliases = AliasMap(args.hgnc)
    cases, excluded, audit = load_cases(args.cases, aliases)
    audit_records = audit.to_dict("records")
    print(f"[prepare] Selected {len(cases)} cases; excluded {len(excluded)} with no valid HPO terms", flush=True)
    per = pd.read_csv(args.pgr_per_case, sep="\t", dtype=str, keep_default_na=False)
    rank_root = Path(args.pgr_ranked_genes)
    def write(out):
        (out/"cases_hpo").mkdir(); (out/"rankings"/"PhenGeneRanker").mkdir(parents=True)
        previous_rankings = Path(args.out)/"rankings"
        if previous_rankings.is_dir():
            for method_dir in previous_rankings.iterdir():
                if method_dir.is_dir() and method_dir.name != "PhenGeneRanker":
                    shutil.copytree(method_dir, out/"rankings"/method_dir.name)
                    print(f"[prepare] Preserved existing {method_dir.name} rankings", flush=True)
        cases.to_csv(out/"case_manifest.tsv", sep="\t", index=False)
        excluded.to_csv(out/"excluded_cases.tsv", sep="\t", index=False)
        for row in cases.to_dict("records"):
            (out/"cases_hpo"/row["case_file"]).write_text(row["hpo_terms"].replace(";","\n")+"\n")
        converted, missing = 0, []
        prediction_issue_counts = Counter()
        by_case = {r["case_id"]:r for r in cases.to_dict("records")}
        records=per.to_dict("records"); total=len(records)
        for index,rec in enumerate(records,1):
            cid = rec.get("case_id", "")
            if cid not in by_case: continue
            source = Path(rec.get("rank_file", "")); source = source if source.is_absolute() else rank_root.parent/source
            if not source.exists(): missing.append(cid); continue
            file_started=time.perf_counter()
            ranks = pd.read_csv(source, sep="\t", usecols=["case_id","rank","gene_symbol"],
                                dtype=str, keep_default_na=False)
            ids = set(ranks.case_id)-{""}
            if ids != {cid}: raise ValueError(f"case mismatch in {source}: {ids}")
            ranks["_rank"] = pd.to_numeric(ranks["rank"], errors="raise")
            if (ranks._rank <= 0).any(): raise ValueError(f"nonpositive rank: {source}")
            # Blank symbols cannot contribute to a symbol ranking. Count them in bulk
            # instead of passing ~16k blanks per file through Python/audit loops.
            normalized = ranks["gene_symbol"].str.strip()
            blank_count = int(normalized.eq("").sum())
            prediction_issue_counts["unmapped_blank"] += blank_count
            nonblank = ranks.loc[normalized.ne("")].sort_values("_rank", kind="stable")
            genes=[]; seen=set(); audited_issues=set()
            for raw in nonblank.gene_symbol:
                gene, status, src = aliases.resolve(raw)
                if gene and gene not in seen:
                    seen.add(gene); genes.append(gene)
                if status != "unchanged":
                    prediction_issue_counts[status] += 1
                    issue=(str(raw),gene,status,src)
                    if issue not in audited_issues:
                        audited_issues.add(issue)
                        audit_records.append({"case_id":cid,"method":"PhenGeneRanker","original":raw,
                                              "normalized":gene,"status":status,"mapping_source":src})
            (out/"rankings"/"PhenGeneRanker"/filename(cid)).write_text("\n".join(genes)+("\n" if genes else ""))
            converted += 1
            elapsed=time.perf_counter()-file_started
            if converted == 1 or converted % 10 == 0 or index == total:
                print(f"[prepare] PGR {converted}/{len(cases)} {cid}: {len(genes)} symbols, "
                      f"{blank_count} blanks, {elapsed:.2f}s", flush=True)
        pd.DataFrame(audit_records).to_csv(out/"alias_resolution_audit.tsv", sep="\t", index=False)
        pd.DataFrame({"case_id":missing,"status":"missing_rank_file"}).to_csv(out/"preparation_status.tsv",sep="\t",index=False)
        report={"total":int(len(cases)+len(excluded)),"evaluable":len(cases),"excluded":len(excluded),
                "pgr_converted":converted,"pgr_missing":len(missing),"pgr_status_counts":dict(Counter(per.evaluation_status))}
        report["pgr_prediction_symbol_issue_counts"] = dict(prediction_issue_counts)
        (out/"preparation_report.json").write_text(json.dumps(report,indent=2,sort_keys=True)+"\n")
    atomic_dir(args.out, write)
    print(f"[prepare] Complete: {args.out}", flush=True)


def read_ranking(path, aliases):
    if not path.exists(): return [], "missing_file"
    genes=[]; seen=set()
    for raw in path.read_text().splitlines():
        gene, status, _ = aliases.resolve(raw)
        if gene and gene not in seen:
            seen.add(gene); genes.append(gene)
    return genes, "empty_ranking" if not genes else "ranked"


def holm(p):
    order=np.argsort(p); out=np.ones(len(p)); running=0
    for i, idx in enumerate(order):
        running=max(running, min(1.0,(len(p)-i)*p[idx])); out[idx]=running
    return out


def evaluate(args):
    print(f"[evaluate] Loading fixed cohort from {args.cases}", flush=True)
    aliases=AliasMap(args.hgnc); cases, excluded, _=load_cases(args.cases, aliases)
    methods=sorted(p.name for p in Path(args.rankings).iterdir() if p.is_dir())
    if not methods: raise ValueError("no method directories")
    print(f"[evaluate] Methods: {', '.join(methods)}; cases per method: {len(cases)}", flush=True)
    rows=[]
    for method in methods:
        print(f"[evaluate] Scoring {method}", flush=True)
        known={filename(c) for c in cases.case_id}; extra={p.name for p in (Path(args.rankings)/method).glob("*.txt")}-known
        if extra: raise ValueError(f"unknown files for {method}: {sorted(extra)[:5]}")
        for case in cases.to_dict("records"):
            genes,status=read_ranking(Path(args.rankings)/method/case["case_file"], aliases)
            try: rank=genes.index(case["causal_gene_normalized"])+1
            except ValueError: rank=None
            reason="ranked" if rank else (status if status != "ranked" else "causal_gene_absent")
            row={"method":method,"case_id":case["case_id"],"causal_gene_normalized":case["causal_gene_normalized"],
                 "causal_rank":rank if rank else "","reciprocal_rank":1/rank if rank else 0.0,"status":reason}
            row.update({f"hit_at_{k}":int(bool(rank and rank<=k)) for k in KS}); rows.append(row)
        print(f"[evaluate] Scored {method}: {len(cases)} cases", flush=True)
    per=pd.DataFrame(rows); out=Path(args.out); out.mkdir(parents=True,exist_ok=True)
    per.to_csv(out/"per_case_metrics.tsv",sep="\t",index=False)
    per[["method","case_id","status"]].to_csv(out/"method_case_status.tsv",sep="\t",index=False)
    rng=np.random.default_rng(args.seed); indices=rng.integers(0,len(cases),size=(args.bootstrap_resamples,len(cases)))
    metrics=[]
    for method,g in per.groupby("method",sort=True):
        g=g.set_index("case_id").loc[cases.case_id]
        item={"method":method,"n_cases":len(g),"n_ranked":int((g.causal_rank!="").sum()),"n_missed":int((g.causal_rank=="").sum()),
              "mrr":g.reciprocal_rank.mean(),"median_rank_among_ranked":pd.to_numeric(g.causal_rank,errors="coerce").median(),
              "median_rank_fixed":pd.to_numeric(g.causal_rank,errors="coerce").fillna(args.gene_universe+1).median()}
        for metric in ["reciprocal_rank",*[f"hit_at_{k}" for k in KS]]:
            values=g[metric].to_numpy(float); name="mrr" if metric=="reciprocal_rank" else metric
            item[name]=values.mean(); boots=values[indices].mean(1)
            item[name+"_ci_low"],item[name+"_ci_high"]=np.quantile(boots,[.025,.975])
        metrics.append(item)
    md=pd.DataFrame(metrics); md.to_csv(out/"metrics.tsv",sep="\t",index=False)
    (out/"metrics.json").write_text(json.dumps(metrics,indent=2,default=lambda x: x.item() if hasattr(x,"item") else str(x))+"\n")
    sig=[]; base=args.reference
    if base in methods:
        a=per[per.method==base].set_index("case_id").loc[cases.case_id].reciprocal_rank.to_numpy()
        for method in methods:
            if method==base: continue
            b=per[per.method==method].set_index("case_id").loc[cases.case_id].reciprocal_rank.to_numpy(); d=a-b
            p=1.0 if np.all(d==0) else float(wilcoxon(d,alternative="greater",zero_method="pratt").pvalue)
            sig.append({"reference":base,"baseline":method,"p_raw":p,"mean_rr_difference":d.mean(),
                        "median_rr_difference":np.median(d),"wins":int((d>0).sum()),"ties":int((d==0).sum()),"losses":int((d<0).sum())})
    if sig:
        for row,adj in zip(sig,holm([r["p_raw"] for r in sig])): row["p_holm"]=adj
    pd.DataFrame(sig).to_csv(out/"significance.tsv",sep="\t",index=False)
    meta={"n_cases":len(cases),"n_excluded":len(excluded),"methods":methods,"ks":KS,"seed":args.seed,
          "bootstrap_resamples":args.bootstrap_resamples,"unranked_sentinel":args.gene_universe+1,"wilcoxon_zero_method":"pratt"}
    (out/"evaluation_metadata.json").write_text(json.dumps(meta,indent=2,default=lambda x: list(x) if isinstance(x,tuple) else x)+"\n")
    print(f"[evaluate] Complete: {out}", flush=True)


def main():
    p=argparse.ArgumentParser(); sub=p.add_subparsers(dest="command",required=True)
    a=sub.add_parser("prepare"); a.add_argument("--cases",required=True); a.add_argument("--pgr-per-case",required=True); a.add_argument("--pgr-ranked-genes",required=True); a.add_argument("--hgnc"); a.add_argument("--out",required=True); a.set_defaults(func=prepare)
    a=sub.add_parser("evaluate"); a.add_argument("--cases",required=True); a.add_argument("--rankings",required=True); a.add_argument("--hgnc"); a.add_argument("--out",required=True); a.add_argument("--reference",default="PhenGeneRanker"); a.add_argument("--gene-universe",type=int,default=21592); a.add_argument("--bootstrap-resamples",type=int,default=2000); a.add_argument("--seed",type=int,default=42); a.set_defaults(func=evaluate)
    args=p.parse_args(); args.func(args)

if __name__ == "__main__": main()
