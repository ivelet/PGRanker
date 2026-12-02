#!/usr/bin/env python3
"""Create auditable Benchmark-277 HPO perturbation query manifests.

The three input-level experiments are runnable for all methods because they
alter only the patient query.  ``knowledge_base`` rows are deliberately not
created here: changing method-internal annotations requires rebuilt, frozen
resources for each method and is handled by the resource-variant validator.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import shutil
from collections import defaultdict
from pathlib import Path

import numpy as np
import pandas as pd

from source.benchmark.comparison import filename
from source.perturbation.hpo_ontology import HPOOntology

EXPERIMENTS = ("dropout", "ancestor", "noise")


def parse_floats(value: str) -> list[float]:
    values = [float(item) for item in value.split(",") if item.strip()]
    if not values or any(item < 0 or item >= 1 for item in values):
        raise argparse.ArgumentTypeError("fractions must be comma-separated values in [0,1)")
    return sorted(set(values))


def parse_ints(value: str) -> list[int]:
    values = [int(item) for item in value.split(",") if item.strip()]
    if not values or any(item < 0 for item in values):
        raise argparse.ArgumentTypeError("steps must be comma-separated non-negative integers")
    return sorted(set(values))


def stable_rng(seed: int, *parts: object) -> np.random.Generator:
    text = "\x1f".join([str(seed), *(str(part) for part in parts)])
    digest = hashlib.sha256(text.encode("utf-8")).digest()
    return np.random.default_rng(int.from_bytes(digest[:8], "little"))


def condition_label(prefix: str, value: float | int) -> str:
    if isinstance(value, float):
        return f"{prefix}_{int(round(value * 100)):03d}"
    return f"{prefix}_{value}"


def query_id(experiment: str, arm: str, condition: str, repeat: int, case_id: str) -> str:
    return f"{experiment}__{arm}__{condition}__r{repeat:03d}__{case_id}"


def common_row(case: dict, experiment: str, arm: str, condition: str,
               severity: float, repeat: int, terms: list[str], audit: dict) -> dict:
    qid = query_id(experiment, arm, condition, repeat, case["case_id"])
    original = [item for item in case["hpo_terms"].split(";") if item]
    return {
        "case_id": qid,
        "query_id": qid,
        "source_case_id": case["case_id"],
        "cohort": case["cohort"],
        "causal_gene": case["causal_gene_normalized"],
        "causal_gene_normalized": case["causal_gene_normalized"],
        "experiment": experiment,
        "arm": arm,
        "condition": condition,
        "severity": severity,
        "actual_severity": audit.get(
            "actual_removal_fraction", audit.get("actual_change_fraction", severity)
        ),
        "repeat": repeat,
        "n_hpo_original": len(original),
        "n_hpo_perturbed": len(terms),
        "hpo_terms": ";".join(terms),
        "case_file": filename(qid),
        "transformation_audit": json.dumps(audit, sort_keys=True, separators=(",", ":")),
    }


def prepare_dropout(cases: list[dict], fractions: list[float], repeats: int,
                    seed: int) -> list[dict]:
    rows: list[dict] = []
    for case in cases:
        original = case["hpo_terms"].split(";")
        for repeat in range(repeats):
            order = stable_rng(seed, "dropout", case["case_id"], repeat).permutation(len(original))
            for fraction in fractions:
                if fraction == 0 and repeat > 0:
                    continue
                keep = max(1, int(math.ceil(len(original) * (1.0 - fraction))))
                chosen_indices = set(int(index) for index in order[:keep])
                terms = [term for index, term in enumerate(original) if index in chosen_indices]
                condition = condition_label("removed", fraction)
                rows.append(common_row(
                    case, "dropout", "removal", condition, fraction, repeat, terms,
                    {"removed_terms": [term for index, term in enumerate(original)
                                       if index not in chosen_indices],
                     "requested_removal_fraction": fraction,
                     "actual_removal_fraction": (len(original) - len(terms)) / len(original)},
                ))
    return rows


def prepare_ancestor(cases: list[dict], steps: list[int], ontology: HPOOntology) -> list[dict]:
    rows: list[dict] = []
    for case in cases:
        original = case["hpo_terms"].split(";")
        for step in steps:
            # Preserve the submitted terms exactly at the zero-perturbation
            # baseline.  At positive steps, resolve alt_ids before walking the
            # ontology so valid historical identifiers are actually coarsened.
            mapped = (
                original.copy() if step == 0
                else [ontology.ancestor_at(term, step) for term in original]
            )
            terms = list(dict.fromkeys(mapped))
            replacements = [
                {"original": source, "replacement": target}
                for source, target in zip(original, mapped) if source != target
            ]
            rows.append(common_row(
                case, "ancestor", "coarsening", condition_label("steps", step),
                float(step), 0, terms,
                {"ancestor_steps": step, "replacements": replacements,
                 "duplicates_collapsed": len(mapped) - len(terms)},
            ))
    return rows


class NoiseSampler:
    def __init__(self, ontology: HPOOntology, allowed: set[str] | None = None):
        active = ontology.active_terms()
        if allowed is not None:
            active = [term for term in active if term in allowed]
        by_depth: dict[int, list[str]] = defaultdict(list)
        for term in active:
            by_depth[ontology.depth[term]].append(term)
        self.ontology = ontology
        self.by_depth = {depth: sorted(terms) for depth, terms in by_depth.items()}
        self.allowed_terms = tuple(
            term for depth in sorted(self.by_depth) for term in self.by_depth[depth]
        )
        self._case_pool_cache: dict[frozenset[str], tuple[str, ...]] = {}

    def canonical_terms(self, terms: set[str] | list[str]) -> frozenset[str]:
        canonical = frozenset(
            value for term in terms
            if (value := self.ontology.canonical(term)) is not None
        )
        if len(canonical) != len(set(terms)):
            unknown = sorted(
                term for term in set(terms) if self.ontology.canonical(term) is None
            )
            if unknown:
                raise ValueError(f"noise source contains unknown HPO terms: {unknown[:5]}")
        return canonical

    def case_pool(self, original_terms: set[str] | list[str]) -> tuple[str, ...]:
        """Terms recognized by all methods and unrelated to the whole case."""
        original = self.canonical_terms(original_terms)
        cached = self._case_pool_cache.get(original)
        if cached is not None:
            return cached
        pool = tuple(
            term for term in self.allowed_terms
            if term not in original
            and all(not self.ontology.related(source, term) for source in original)
        )
        self._case_pool_cache[original] = pool
        return pool

    def candidates(self, source: str, forbidden: set[str]) -> list[str]:
        source = self.ontology.canonical(source)
        if source is None:
            return []
        depth = self.ontology.depth[source]
        forbidden_canonical = self.canonical_terms(forbidden)
        return sorted(
            (
                term for term in self.allowed_terms
                if term not in forbidden_canonical
                and not self.ontology.related(source, term)
            ),
            key=lambda term: (
                abs(self.ontology.depth[term] - depth),
                self.ontology.depth[term] > depth,
                term,
            ),
        )

    def draw(self, source_order: list[str], count: int, forbidden: set[str],
             rng: np.random.Generator) -> list[str]:
        if count == 0:
            return []
        if len(source_order) < count:
            raise ValueError(f"received {len(source_order)} noise sources for {count} terms")
        pool = self.case_pool(forbidden)
        if len(pool) < count:
            raise ValueError(
                f"only {len(pool)} HPO terms are unrelated to all case phenotypes; "
                f"cannot select {count} unique noise terms"
            )
        available_by_depth: dict[int, list[str]] = defaultdict(list)
        for term in pool:
            available_by_depth[self.ontology.depth[term]].append(term)
        selected: list[str] = []
        for raw_source in source_order[:count]:
            source = self.ontology.canonical(raw_source)
            if source is None:
                raise ValueError(f"noise source is unknown in the ontology: {raw_source}")
            source_depth = self.ontology.depth[source]
            candidate_depths = [
                depth for depth, terms in available_by_depth.items() if terms
            ]
            chosen_depth = min(
                candidate_depths,
                key=lambda depth: (
                    abs(depth - source_depth), depth > source_depth, depth
                ),
            )
            candidates = available_by_depth[chosen_depth]
            selected.append(candidates.pop(int(rng.integers(0, len(candidates)))))
        return selected


def prepare_noise(cases: list[dict], fractions: list[float], repeats: int,
                  seed: int, sampler: NoiseSampler) -> list[dict]:
    rows: list[dict] = []
    for case in cases:
        original = case["hpo_terms"].split(";")
        # One shared unmodified point for the two noise arms.
        rows.append(common_row(
            case, "noise", "none", "changed_000", 0.0, 0, original,
            {"mode": "none", "requested_change_fraction": 0.0},
        ))
        positive = [value for value in fractions if value > 0]
        for repeat in range(repeats):
            rng = stable_rng(seed, "noise", case["case_id"], repeat)
            source_order = [original[int(index)] for index in rng.permutation(len(original))]
            max_add = max(int(math.ceil(len(original) * value)) for value in positive)
            addition_sources = (
                source_order * (1 + max_add // len(source_order))
            )[:max_add]
            additions = sampler.draw(
                addition_sources, max_add, set(original), rng,
            )
            max_sub = min(len(original) - 1, max_add)
            substitutes = sampler.draw(source_order[:max_sub], max_sub, set(original), rng)
            for fraction in positive:
                requested = int(math.ceil(len(original) * fraction))
                count_add = requested
                added = additions[:count_add]
                rows.append(common_row(
                    case, "noise", "addition", condition_label("changed", fraction),
                    fraction, repeat, [*original, *added],
                    {"mode": "addition", "requested_change_fraction": fraction,
                     "added_terms": added, "actual_changed_terms": len(added),
                     "actual_change_fraction": len(added) / len(original),
                     "unrelated_to_all_original_terms": True,
                     "source_terms": addition_sources[:count_add]},
                ))
                count_sub = min(len(original) - 1, requested)
                removed = source_order[:count_sub]
                replacement = substitutes[:count_sub]
                retained = [term for term in original if term not in set(removed)]
                rows.append(common_row(
                    case, "noise", "substitution", condition_label("changed", fraction),
                    fraction, repeat, [*retained, *replacement],
                    {"mode": "substitution", "requested_change_fraction": fraction,
                     "removed_terms": removed, "added_terms": replacement,
                     "actual_changed_terms": count_sub,
                     "actual_change_fraction": count_sub / len(original),
                     "unrelated_to_all_original_terms": True},
                ))
    return rows


def load_allowed_vocabulary(paths: list[Path], ontology: HPOOntology) -> set[str] | None:
    if not paths:
        return None
    vocabularies = []
    for path in paths:
        values = {
            canonical for raw in path.read_text().splitlines()
            if (canonical := ontology.canonical(raw.strip())) is not None
        }
        if not values:
            raise ValueError(f"recognized-vocabulary file is empty: {path}")
        vocabularies.append(values)
    return set.intersection(*vocabularies)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path,
                        default=Path("data/release/benchmark_277/case_manifest.tsv"))
    parser.add_argument("--ontology", type=Path, default=Path("data/runtime/PGRanker/resources/hp.obo"))
    parser.add_argument("--out", type=Path, default=Path("results/release/PGRanker/perturbations_prepared"))
    parser.add_argument("--min-hpo", type=int, default=5)
    parser.add_argument("--repeats", type=int, default=20)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--fractions", type=parse_floats, default=parse_floats("0,0.25,0.5,0.75"))
    parser.add_argument("--ancestor-steps", type=parse_ints, default=parse_ints("0,1,2,3"))
    parser.add_argument("--experiments", default=",".join(EXPERIMENTS),
                        help="Comma-separated subset of dropout,ancestor,noise")
    parser.add_argument("--recognized-vocabulary", action="append", type=Path, default=[],
                        help="One HPO ID per line; noise terms use the intersection of all supplied files")
    parser.add_argument("--overwrite", action="store_true")
    args = parser.parse_args()
    if args.min_hpo < 2:
        parser.error("--min-hpo must be at least 2")
    if args.repeats < 1:
        parser.error("--repeats must be positive")
    experiments = [item.strip() for item in args.experiments.split(",") if item.strip()]
    unknown = set(experiments) - set(EXPERIMENTS)
    if unknown:
        parser.error(f"unknown experiments: {sorted(unknown)}")
    if args.out.exists():
        if not args.overwrite:
            raise FileExistsError(f"{args.out} exists; pass --overwrite")
        shutil.rmtree(args.out)
    args.out.mkdir(parents=True)
    cases_hpo = args.out / "cases_hpo"
    cases_hpo.mkdir()

    manifest = pd.read_csv(args.manifest, sep="\t", dtype=str, keep_default_na=False)
    required = {"case_id", "cohort", "causal_gene_normalized", "hpo_terms", "n_hpo"}
    if not required.issubset(manifest.columns):
        raise ValueError(f"manifest lacks columns {sorted(required-set(manifest.columns))}")
    manifest["n_hpo"] = pd.to_numeric(manifest["n_hpo"], errors="raise")
    eligible = manifest.loc[manifest["n_hpo"] >= args.min_hpo].copy()
    if eligible.empty:
        raise ValueError("no eligible cases")
    ontology = HPOOntology.from_obo(args.ontology)
    for term_string in eligible["hpo_terms"]:
        missing = [term for term in term_string.split(";") if ontology.canonical(term) is None]
        if missing:
            raise ValueError(f"manifest contains HPO terms absent/obsolete in ontology: {missing[:5]}")
    cases = eligible.to_dict("records")
    allowed = load_allowed_vocabulary(args.recognized_vocabulary, ontology)
    rows: list[dict] = []
    if "dropout" in experiments:
        rows.extend(prepare_dropout(cases, args.fractions, args.repeats, args.seed))
    if "ancestor" in experiments:
        rows.extend(prepare_ancestor(cases, args.ancestor_steps, ontology))
    if "noise" in experiments:
        rows.extend(prepare_noise(cases, args.fractions, args.repeats, args.seed,
                                  NoiseSampler(ontology, allowed)))
    queries = pd.DataFrame(rows)
    if queries["query_id"].duplicated().any():
        raise ValueError("generated duplicate query IDs")
    if (queries["n_hpo_perturbed"] < 1).any():
        raise ValueError("a generated query has no HPO terms")
    for row in queries.to_dict("records"):
        (cases_hpo / row["case_file"]).write_text(row["hpo_terms"].replace(";", "\n") + "\n")
    queries.to_csv(args.out / "query_manifest.tsv", sep="\t", index=False)
    eligible.to_csv(args.out / "eligible_cases.tsv", sep="\t", index=False)
    manifest.loc[manifest["n_hpo"] < args.min_hpo].to_csv(
        args.out / "ineligible_cases.tsv", sep="\t", index=False)
    counts = (
        queries.groupby(["experiment", "arm", "condition", "severity", "repeat"], as_index=False)
        .agg(n_cases=("source_case_id", "size"),
             mean_actual_severity=("actual_severity", "mean"),
             median_original_hpo=("n_hpo_original", "median"),
             median_perturbed_hpo=("n_hpo_perturbed", "median"))
    )
    counts.to_csv(args.out / "condition_manifest.tsv", sep="\t", index=False)
    metadata = {
        "source_manifest": str(args.manifest), "ontology": str(args.ontology),
        "n_source_cases": int(len(manifest)), "n_eligible_cases": int(len(eligible)),
        "min_hpo": args.min_hpo, "repeats": args.repeats, "seed": args.seed,
        "fractions": args.fractions, "ancestor_steps": args.ancestor_steps,
        "experiments": experiments, "n_queries": int(len(queries)),
        "noise_vocabulary_files": [str(path) for path in args.recognized_vocabulary],
        "noise_vocabulary_size": len(allowed) if allowed is not None else len(ontology.active_terms()),
        "knowledge_base_experiment_included": False,
        "knowledge_base_reason": (
            "Requires separately rebuilt method-internal resources; standard input runners "
            "must not be used to label a knowledge-base perturbation."
        ),
    }
    (args.out / "metadata.json").write_text(json.dumps(metadata, indent=2) + "\n")
    print(f"Prepared {len(queries)} queries from {len(eligible)} eligible cases in {args.out}")


if __name__ == "__main__":
    main()
