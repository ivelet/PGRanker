#!/usr/bin/env python3
"""Run independent GADO cohort shards concurrently and combine their audits."""
from __future__ import annotations

import argparse
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import pandas as pd


def complete_manifest(path: Path, expected: int) -> bool:
    if not path.is_file() or not path.stat().st_size:
        return False
    try:
        result = pd.read_csv(path, sep="\t", dtype=str)
    except Exception:
        return False
    return len(result) == expected and "status" in result


def main():
    parser = argparse.ArgumentParser()
    for name in (
        "manifest", "work", "rankings", "hgnc", "jar", "ontology",
        "prediction-info", "predictions", "genes",
    ):
        parser.add_argument("--" + name, required=True)
    parser.add_argument("--java", default="java")
    parser.add_argument("--workers", type=int, default=1)
    parser.add_argument("--force", action="store_true")
    args = parser.parse_args()

    manifest_path = Path(args.manifest).resolve()
    manifest = pd.read_csv(manifest_path, sep="\t", dtype=str)
    if manifest.empty:
        raise SystemExit("GADO manifest contains no queries")
    workers = min(max(1, args.workers), len(manifest))
    work = Path(args.work).resolve()
    shards_root = work / "shards"
    shards_root.mkdir(parents=True, exist_ok=True)

    shards = [[] for _ in range(workers)]
    for index, row in enumerate(manifest.to_dict("records")):
        shards[index % workers].append(row)

    common = [
        "--rankings", str(Path(args.rankings).resolve()),
        "--hgnc", str(Path(args.hgnc).resolve()),
        "--jar", str(Path(args.jar).resolve()),
        "--ontology", str(Path(args.ontology).resolve()),
        "--prediction-info", str(Path(args.prediction_info).resolve()),
        "--predictions", str(Path(args.predictions).resolve()),
        "--genes", str(Path(args.genes).resolve()),
        "--java", args.java,
        "--cleanup-prioritized",
    ]

    def run_shard(worker_index: int, rows: list[dict]) -> dict:
        shard = shards_root / f"worker_{worker_index:03d}"
        shard.mkdir(parents=True, exist_ok=True)
        shard_manifest = shard / "query_manifest.tsv"
        pd.DataFrame(rows, columns=manifest.columns).to_csv(
            shard_manifest, sep="\t", index=False)
        conversion = shard / "work" / "conversion_manifest.tsv"
        if not args.force and complete_manifest(conversion, len(rows)):
            return {"worker": worker_index, "queries": len(rows), "status": "validated_existing"}

        command = [
            sys.executable, "-m", "source.benchmark.run_gado",
            "--manifest", str(shard_manifest),
            "--work", str(shard / "work"),
            *common,
        ]
        if args.force:
            command.append("--force")
        started = time.time()
        completed = subprocess.run(command, text=True, capture_output=True)
        (shard / "runner.stdout.log").write_text(completed.stdout)
        (shard / "runner.stderr.log").write_text(completed.stderr)
        if completed.returncode:
            raise RuntimeError(
                f"GADO worker {worker_index} failed after {time.time()-started:.1f}s:\n"
                f"{(completed.stderr or completed.stdout)[-4000:]}"
            )
        if not complete_manifest(conversion, len(rows)):
            raise RuntimeError(f"GADO worker {worker_index} returned an incomplete conversion manifest")
        print(
            f"[GADO] worker {worker_index + 1}/{workers} completed "
            f"{len(rows)} queries in {time.time()-started:.1f}s",
            flush=True,
        )
        return {"worker": worker_index, "queries": len(rows), "status": "completed"}

    worker_status = []
    with ThreadPoolExecutor(max_workers=workers) as executor:
        futures = {
            executor.submit(run_shard, worker_index, rows): worker_index
            for worker_index, rows in enumerate(shards)
        }
        for future in as_completed(futures):
            worker_status.append(future.result())
            pd.DataFrame(worker_status).sort_values("worker").to_csv(
                work / "worker_manifest.tsv", sep="\t", index=False)

    conversions = []
    unsupported = []
    normalization = []
    for worker_index in range(workers):
        shard_work = shards_root / f"worker_{worker_index:03d}" / "work"
        conversions.append(pd.read_csv(shard_work / "conversion_manifest.tsv", sep="\t", dtype=str))
        for filename, destination in (
            ("unsupported_queries.tsv", unsupported),
            ("hpo_normalization.tsv", normalization),
        ):
            path = shard_work / filename
            if path.is_file() and path.stat().st_size:
                destination.append(pd.read_csv(path, sep="\t", dtype=str))

    combined = pd.concat(conversions, ignore_index=True)
    order = {case_id: index for index, case_id in enumerate(manifest.case_id)}
    combined["_order"] = combined.case_id.map(order)
    combined.sort_values("_order").drop(columns="_order").to_csv(
        work / "conversion_manifest.tsv", sep="\t", index=False)
    if unsupported:
        pd.concat(unsupported, ignore_index=True).to_csv(
            work / "unsupported_queries.tsv", sep="\t", index=False)
    if normalization:
        pd.concat(normalization, ignore_index=True).to_csv(
            work / "hpo_normalization.tsv", sep="\t", index=False)

    counts = combined.status.value_counts().to_dict()
    print(f"[GADO] parallel run complete: {len(combined)} terminal query statuses {counts}", flush=True)


if __name__ == "__main__":
    main()
