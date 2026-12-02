#!/usr/bin/env python3
"""Run the local CADA release on an existing prepared benchmark cohort.

CADA 0.0.1 takes comma-separated HPO terms and writes ``result.txt`` inside
an output directory.  This adapter deliberately lives outside the generic
baseline runner because that input/output contract is specific to this release.
"""
from __future__ import annotations

import argparse
import csv
import json
import os
from pathlib import Path
import subprocess
import time
from concurrent.futures import ThreadPoolExecutor, as_completed

import pandas as pd

from source.benchmark.comparison import AliasMap, filename
from source.benchmark.run_baseline import convert_table
from source.perturbation.hpo_ontology import HPOOntology


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--manifest", required=True)
    parser.add_argument("--cases-hpo", required=True)
    parser.add_argument("--work", required=True)
    parser.add_argument("--rankings", required=True)
    parser.add_argument("--hgnc", required=True)
    parser.add_argument("--cada-dir", required=True)
    parser.add_argument("--cada-python", required=True)
    parser.add_argument("--ontology",
                        help="HPO OBO used to resolve alt/obsolete input identifiers")
    parser.add_argument("--topn", type=int, default=100000,
                        help="Request all graph genes; CADA silently caps this at its gene universe")
    parser.add_argument("--weighted", action="store_true",
                        help="Use weighted G100 (default is the paper's comparison model: unweighted G100)")
    parser.add_argument("--workers", type=int, default=1,
                        help="Persistent CADA batch workers (default: 1)")
    parser.add_argument("--force", action="store_true")
    return parser.parse_args()


def main():
    args = parse_args()
    if args.workers < 1:
        raise ValueError("--workers must be positive")
    cada_dir = Path(args.cada_dir).resolve()
    cada_python = Path(args.cada_python).resolve()
    manifest = pd.read_csv(args.manifest, sep="\t", dtype=str)
    aliases = AliasMap(args.hgnc)
    ontology = HPOOntology.from_obo(args.ontology) if args.ontology else None
    # The CADA subprocess runs with the external checkout as its cwd. Resolve
    # benchmark paths first so outputs cannot accidentally be written beneath
    # that checkout when callers use the normal relative results/... paths.
    cases_hpo = Path(args.cases_hpo).resolve()
    work = Path(args.work).resolve()
    rankings = Path(args.rankings).resolve() / "CADA"
    work.mkdir(parents=True, exist_ok=True)
    rankings.mkdir(parents=True, exist_ok=True)

    env = os.environ.copy()
    src = str(cada_dir / "src")
    env["PYTHONPATH"] = src + (os.pathsep + env["PYTHONPATH"] if env.get("PYTHONPATH") else "")
    for variable in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
        env[variable] = "1"
    status = []
    started_all = time.time()
    converted = skipped = failed = 0
    print(f"[CADA] Starting {len(manifest)} cases with {'weighted' if args.weighted else 'unweighted'} G100", flush=True)

    pending = []
    hpo_audit = []
    for index, row in enumerate(manifest.to_dict("records"), 1):
        case_id = row["case_id"]
        canonical = rankings / filename(case_id)
        hpo_file = cases_hpo / row["case_file"]
        original_terms = [
            term.strip() for term in hpo_file.read_text().splitlines() if term.strip()
        ]
        normalized_terms = []
        for term in original_terms:
            replacement = ontology.canonical(term) if ontology is not None else term
            if replacement is None:
                raise ValueError(f"{case_id} contains unknown HPO term {term}")
            if replacement not in normalized_terms:
                normalized_terms.append(replacement)
            if replacement != term:
                hpo_audit.append({
                    "case_id": case_id,
                    "original_hpo": term,
                    "replacement_hpo": replacement,
                })
        if canonical.is_file() and canonical.stat().st_size and not args.force:
            status.append({"case_id": case_id, "status": "validated_existing"})
            skipped += 1
            print(f"[CADA] {index}/{len(manifest)} SKIP {case_id}", flush=True)
            continue

        row["_index"] = index
        row["_canonical"] = str(canonical)
        row["_hpo_terms"] = normalized_terms
        pending.append(row)

    pd.DataFrame(
        hpo_audit, columns=("case_id", "original_hpo", "replacement_hpo")
    ).to_csv(work / "hpo_normalization.tsv", sep="\t", index=False)

    compatibility = Path(__file__).with_name("cada_compat.py").resolve()

    def convert_row(row):
        case_id = row["case_id"]
        expected = work / (row["case_file"] + ".out") / "result.txt"
        item = {"case_id": case_id, "output": str(expected)}
        try:
            item["n_genes"] = convert_table(
                expected, Path(row["_canonical"]), aliases,
                symbol_columns=("gene_name", "Gene", "gene", "gene_symbol", "Gene Symbol"),
            )
            if not item["n_genes"]:
                raise ValueError("CADA returned no resolvable genes")
            item["status"] = "converted"
        except Exception as exc:
            item["status"] = "failed"
            item["error"] = str(exc)
        return item

    if args.workers > 1 and pending:
        worker_count = min(args.workers, len(pending))
        batches = [pending[offset::worker_count] for offset in range(worker_count)]
        batch_root = work / "batch_assignments"
        batch_root.mkdir(parents=True, exist_ok=True)

        def run_batch(worker_index, rows):
            batch_input = batch_root / f"worker_{worker_index:03d}.tsv"
            batch_status = batch_root / f"worker_{worker_index:03d}_status.tsv"
            with batch_input.open("w", newline="") as fh:
                writer = csv.DictWriter(
                    fh, fieldnames=("case_id", "hpo_terms", "output"), delimiter="\t"
                )
                writer.writeheader()
                for row in rows:
                    expected = work / (row["case_file"] + ".out") / "result.txt"
                    writer.writerow({
                        "case_id": row["case_id"],
                        "hpo_terms": ",".join(row["_hpo_terms"]),
                        "output": str(expected),
                    })
            command = [
                str(cada_python), str(compatibility), "--cada-dir", str(cada_dir),
                "--batch-input", str(batch_input), "--batch-status", str(batch_status),
                "--topn", str(args.topn),
            ]
            if args.weighted:
                command.append("--weighted")
            batch_started = time.time()
            cp = subprocess.run(command, cwd=cada_dir, env=env, text=True, capture_output=True)
            if cp.returncode:
                raise RuntimeError(
                    f"CADA worker {worker_index} failed after {time.time()-batch_started:.1f}s: "
                    f"{(cp.stderr or cp.stdout)[-4000:]}"
                )
            with batch_status.open(newline="") as fh:
                batch_results = {
                    item["case_id"]: item
                    for item in csv.DictReader(fh, delimiter="\t")
                }
            converted_rows = []
            for row in rows:
                batch_result = batch_results.get(row["case_id"])
                if batch_result is None:
                    converted_rows.append({
                        "case_id": row["case_id"], "status": "failed",
                        "error": "CADA batch worker returned no status row",
                    })
                elif batch_result["status"] == "failed":
                    converted_rows.append({
                        "case_id": row["case_id"], "status": "failed",
                        "error": batch_result.get("error", "CADA query failed"),
                    })
                else:
                    converted_rows.append(convert_row(row))
            print(
                f"[CADA] worker {worker_index}/{worker_count} completed "
                f"{len(rows)} queries in {time.time()-batch_started:.1f}s",
                flush=True,
            )
            return converted_rows

        with ThreadPoolExecutor(max_workers=worker_count) as executor:
            futures = {
                executor.submit(run_batch, worker_index, rows): worker_index
                for worker_index, rows in enumerate(batches)
            }
            for future in as_completed(futures):
                converted_rows = future.result()
                status.extend(converted_rows)
                converted += sum(item["status"] == "converted" for item in converted_rows)
                failed += sum(item["status"] == "failed" for item in converted_rows)
                pd.DataFrame(status).to_csv(work / "run_manifest.tsv", sep="\t", index=False)
    else:
        for row in pending:
            index = row["_index"]
            case_id = row["case_id"]

            hpo_terms = row["_hpo_terms"]
            out_dir = work / (row["case_file"] + ".out")
            expected = out_dir / "result.txt"
            command = [str(cada_python), str(compatibility), "--cada-dir", str(cada_dir),
                       "--output", str(expected), "--hpo-terms", ",".join(hpo_terms),
                       "--topn", str(args.topn)]
            if args.weighted:
                command.append("--weighted")
            print(f"[CADA] {index}/{len(manifest)} RUN  {case_id}", flush=True)
            started = time.time()
            cp = subprocess.run(command, cwd=cada_dir, env=env, text=True, capture_output=True)
            item = {"case_id": case_id, "command": json.dumps(command), "exit_code": cp.returncode,
                    "runtime_seconds": time.time() - started, "output": str(expected),
                    "n_hpo": len(hpo_terms)}
            try:
                if cp.returncode:
                    raise RuntimeError((cp.stderr or cp.stdout)[-2000:])
                item.update(convert_row(row))
                if item["status"] == "failed":
                    raise RuntimeError(item["error"])
                converted += 1
                print(f"[CADA] {index}/{len(manifest)} OK   {case_id}: {item['n_genes']} genes", flush=True)
            except Exception as exc:
                item["status"] = "failed"
                item["error"] = str(exc)
                failed += 1
                print(f"[CADA] {index}/{len(manifest)} FAIL {case_id}: {exc}", flush=True)
            status.append(item)
            pd.DataFrame(status).to_csv(work / "run_manifest.tsv", sep="\t", index=False)

    pd.DataFrame(status).to_csv(work / "run_manifest.tsv", sep="\t", index=False)
    print(f"[CADA] Finished in {(time.time()-started_all)/60:.1f} min: "
          f"converted={converted}, skipped={skipped}, failed={failed}", flush=True)


if __name__ == "__main__":
    main()
