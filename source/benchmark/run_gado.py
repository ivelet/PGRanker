#!/usr/bin/env python3
"""Run GADO 1.0.4's cohort workflow with restart-safe stage checkpoints."""
from __future__ import annotations
import argparse, json, shutil, subprocess, time
from pathlib import Path
import pandas as pd
from source.benchmark.comparison import AliasMap, filename
from source.benchmark.run_baseline import convert_table

def ontology_metadata(path):
    """Return ID aliases and active terms from the exact ontology used by GADO."""
    aliases={}; active=set()
    for block in Path(path).read_text().split("\n\n"):
        lines=block.splitlines()
        ids=[x[4:].strip() for x in lines if x.startswith("id: HP:")]
        if not ids: continue
        primary=ids[0]
        for line in lines:
            if line.startswith("alt_id: HP:"): aliases[line[8:].strip()]=primary
        if "is_obsolete: true" in lines:
            replacements=[x[13:].strip() for x in lines if x.startswith("replaced_by: ")]
            if len(replacements)==1: aliases[primary]=replacements[0]
        else:
            active.add(primary)
    return aliases,active

def normalize_hpo(term, aliases):
    """Resolve an HPO alternative/obsolete-ID chain without risking a loop."""
    seen=set()
    while term in aliases and term not in seen:
        seen.add(term); term=aliases[term]
    return term

def prepare_cohort(manifest, ontology, cohort, work):
    """Write only complete queries supported by GADO and audit every exclusion.

    GADO aborts the entire PROCESS invocation when any query contains one term
    absent from its bundled ontology.  Removing only that term would silently
    change the perturbation presented to this method.  Instead, such a query is
    kept in the evaluation denominator as an explicit method failure/miss while
    all fully supported queries are submitted to GADO unchanged (apart from
    semantically equivalent alternative/obsolete-ID normalization).
    """
    hpo_aliases,active_hpo=ontology_metadata(ontology)
    normalization=[]; unsupported=[]; unsupported_by_case={}; submitted=0
    with Path(cohort).open("w") as fh:
        for row in manifest.to_dict("records"):
            original=row["hpo_terms"].split(";"); normalized=[]
            for term in original:
                replacement=normalize_hpo(term,hpo_aliases)
                if replacement not in normalized: normalized.append(replacement)
                if replacement != term:
                    normalization.append({"case_id":row["case_id"],"original_hpo":term,
                                          "replacement_hpo":replacement})
            missing=[term for term in normalized if term not in active_hpo]
            if missing:
                unsupported_by_case[row["case_id"]]=missing
                unsupported.append({"case_id":row["case_id"],"case_file":row["case_file"],
                                    "unsupported_hpo":";".join(missing),
                                    "n_input_hpo":len(normalized),
                                    "reason":"one or more input terms absent from GADO ontology"})
                continue
            fh.write(row["case_file"]+"\t"+"\t".join(normalized)+"\n")
            submitted+=1
    pd.DataFrame(normalization,columns=["case_id","original_hpo","replacement_hpo"]).to_csv(
        Path(work)/"hpo_normalization.tsv",sep="\t",index=False)
    pd.DataFrame(unsupported,columns=["case_id","case_file","unsupported_hpo","n_input_hpo","reason"]).to_csv(
        Path(work)/"unsupported_queries.tsv",sep="\t",index=False)
    return unsupported_by_case,submitted

def main():
    p=argparse.ArgumentParser()
    for name in ("manifest","work","rankings","hgnc","jar","ontology","prediction-info","predictions","genes"):
        p.add_argument("--"+name,required=True)
    p.add_argument("--java",default="java"); p.add_argument("--force",action="store_true")
    p.add_argument("--cleanup-prioritized",action="store_true",
                   help="Remove GADO's large raw per-query tables after successful canonical conversion")
    a=p.parse_args()
    manifest=pd.read_csv(a.manifest,sep="\t",dtype=str); work=Path(a.work).resolve(); out=work/"prioritized"
    canonical=Path(a.rankings).resolve()/"GADO"; work.mkdir(parents=True,exist_ok=True); canonical.mkdir(parents=True,exist_ok=True)
    aliases=AliasMap(a.hgnc); cohort=work/"case_hpo.tsv"; processed=work/"hpo_processed.tsv"
    process_complete=work/"process.complete.json"; prioritize_complete=work/"prioritize.complete.json"
    unsupported_by_case,submitted=prepare_cohort(manifest,a.ontology,cohort,work)
    print(f"[GADO] ontology preflight: submitted={submitted}, "
          f"unsupported_misses={len(unsupported_by_case)}",flush=True)
    if not submitted:
        raise SystemExit("GADO ontology preflight rejected every query")
    commands=[
      [a.java,"-jar",str(Path(a.jar).resolve()),"--mode","PROCESS","--output",str(processed),"--caseHpo",str(cohort),"--hpoOntology",str(Path(a.ontology).resolve()),"--hpoPredictionsInfo",str(Path(a.prediction_info).resolve())],
      [a.java,"-jar",str(Path(a.jar).resolve()),"--mode","PRIORITIZE","--output",str(out),"--caseHpoProcessed",str(processed),"--genes",str(Path(a.genes).resolve()),"--hpoPredictions",str(Path(a.predictions).resolve())],
    ]
    if a.force:
        process_complete.unlink(missing_ok=True)
        prioritize_complete.unlink(missing_ok=True)
    run=[]
    stages=(
        ("process",commands[0],process_complete),
        ("prioritize",commands[1],prioritize_complete),
    )
    for stage,cmd,marker in stages:
        stage_ready = marker.is_file()
        if stage == "process":
            stage_ready = stage_ready and processed.is_file() and processed.stat().st_size > 0
        else:
            stage_ready = stage_ready and out.is_dir() and any(out.iterdir())
        if stage_ready:
            run.append({"stage":stage,"status":"validated_existing_checkpoint"})
            continue
        if stage == "process":
            processed.unlink(missing_ok=True)
        elif out.exists():
            # A directory without a success marker is an interrupted PRIORITIZE
            # attempt, not a valid checkpoint.  Rebuild only that derived stage.
            shutil.rmtree(out)
        started=time.time(); cp=subprocess.run(cmd,cwd=Path(a.jar).resolve().parent,text=True,capture_output=True)
        item={"stage":stage,"status":"completed" if cp.returncode == 0 else "failed",
              "command":json.dumps(cmd),"exit_code":cp.returncode,
              "runtime_seconds":time.time()-started,"stdout":cp.stdout[-4000:],
              "stderr":cp.stderr[-4000:]}
        run.append(item)
        pd.DataFrame(run).to_csv(work/"workflow_manifest.tsv",sep="\t",index=False)
        if cp.returncode: raise SystemExit(f"GADO {stage} failed:\n{(cp.stderr or cp.stdout)[-4000:]}")
        if stage == "process" and (not processed.is_file() or not processed.stat().st_size):
            raise SystemExit("GADO PROCESS exited successfully but produced no processed HPO file")
        if stage == "prioritize" and (not out.is_dir() or not any(out.iterdir())):
            raise SystemExit("GADO PRIORITIZE exited successfully but produced no result files")
        marker.write_text(json.dumps({"stage":stage,"completed_at_unix":time.time()})+"\n")
    pd.DataFrame(run).to_csv(work/"workflow_manifest.tsv",sep="\t",index=False)
    results=[]; files=[x for x in out.rglob("*") if x.is_file()]
    files_by_name={}
    for result_file in files:
        files_by_name.setdefault(result_file.name,[]).append(result_file)
    for row in manifest.to_dict("records"):
        cid=row["case_id"]; sample=row["case_file"]; dst=canonical/filename(cid)
        if cid in unsupported_by_case:
            results.append({"case_id":cid,"sample":sample,"status":"failed",
                            "error":"GADO ontology does not support input HPO term(s): "+
                                    ";".join(unsupported_by_case[cid])})
            continue
        if dst.is_file() and dst.stat().st_size and not a.force:
            results.append({"case_id":cid,"sample":sample,"status":"validated_existing"})
            continue
        candidate_names=(sample,sample+".txt",Path(sample).stem+".txt")
        candidates=[item for name in candidate_names for item in files_by_name.get(name,())]
        if not candidates:
            candidates=[x for x in files if x.name.startswith(sample)]
        item={"case_id":cid,"sample":sample}
        try:
            if not candidates: raise FileNotFoundError(f"no GADO output for sample {sample}")
            item["source"]=str(candidates[0]); item["n_genes"]=convert_table(candidates[0],dst,aliases,symbol_columns=("Hgnc","HGNC","Gene","gene_symbol")); item["status"]="converted"
        except Exception as e: item["status"]="failed"; item["error"]=str(e)
        results.append(item)
    pd.DataFrame(results).to_csv(work/"conversion_manifest.tsv",sep="\t",index=False)
    ok=sum(x["status"] in ("converted","validated_existing") for x in results)
    conversion_failures=sum(
        x["status"] == "failed" and x["case_id"] not in unsupported_by_case
        for x in results
    )
    if a.cleanup_prioritized and conversion_failures == 0 and out.exists():
        shutil.rmtree(out)
    print(f"[GADO] available={ok}, failed={len(results)-ok}",flush=True)
    if conversion_failures:
        raise SystemExit(
            f"GADO produced {conversion_failures} unexpected conversion failure(s); "
            "raw prioritized outputs were retained for diagnosis"
        )

if __name__=="__main__": main()
