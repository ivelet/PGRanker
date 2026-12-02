"""Frozen direct HPO-to-gene lookup utilities for PGRanker.

Uses repository-local HPO resources:
  phenotype.hpoa         OMIM -> HPO profiles
  phenotype_to_genes.txt HPO -> Entrez gene associations

Both files are tab-separated and header-aware.
"""
from __future__ import annotations

import re
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable

import numpy as np
import pandas as pd
from scipy import sparse


def canonical_hpo(value: str) -> str:
    text = str(value).strip().upper().replace("_", ":")
    if not re.fullmatch(r"HP:\d{7}", text):
        raise ValueError(f"Invalid HPO identifier: {value!r}")
    return text


def canonical_omim(value: str) -> str:
    text = str(value).strip()
    return text.split(":", 1)[1].strip() if text.upper().startswith("OMIM:") else text


def _header_map(columns) -> dict[str, str]:
    return {str(c).strip().lower(): c for c in columns}


def load_hpo_by_omim(hpoa_path: Path) -> dict[str, set[str]]:
    """Read positive phenotype annotations from a standard HPOA file.

    Expected current columns include:
      database_id, disease_name, qualifier, hpo_id, ..., aspect, ...
    Keeps OMIM rows with aspect P; excludes qualifier NOT.
    """
    df = pd.read_csv(Path(hpoa_path), sep="\t", comment="#", dtype=str)
    cols = _header_map(df.columns)
    database_col = cols.get("database_id")
    hpo_col = cols.get("hpo_id")
    qualifier_col = cols.get("qualifier")
    aspect_col = cols.get("aspect")

    if database_col is None or hpo_col is None:
        raise ValueError(
            f"{hpoa_path} must contain database_id and hpo_id columns; "
            f"found {list(df.columns)}"
        )

    keep = df[database_col].fillna("").str.upper().str.startswith("OMIM:")
    if qualifier_col is not None:
        keep &= ~df[qualifier_col].fillna("").str.strip().str.upper().eq("NOT")
    if aspect_col is not None:
        keep &= df[aspect_col].fillna("").str.strip().eq("P")

    out: dict[str, set[str]] = {}
    for db_id, hp_id in zip(df.loc[keep, database_col], df.loc[keep, hpo_col]):
        try:
            out.setdefault(canonical_omim(db_id), set()).add(canonical_hpo(hp_id))
        except ValueError:
            continue
    return out


def load_hpo_to_gene_edges(
    phenotype_to_genes_path: Path,
    valid_gene_ids: set[int],
) -> tuple[dict[str, dict[int, float]], pd.DataFrame]:
    """Load HPO->Entrez associations from phenotype_to_genes.txt.

    The resource is unweighted, so each distinct HPO-gene edge receives weight 1.
    Duplicate disease-specific rows for the same HPO/gene are deduplicated.
    """
    df = pd.read_csv(Path(phenotype_to_genes_path), sep="\t", dtype=str)
    cols = _header_map(df.columns)
    hpo_col = cols.get("hpo_id")
    gene_col = cols.get("ncbi_gene_id")
    if hpo_col is None or gene_col is None:
        raise ValueError(
            f"{phenotype_to_genes_path} must contain hpo_id and ncbi_gene_id columns; "
            f"found {list(df.columns)}"
        )

    df = df[[hpo_col, gene_col]].copy()
    df.columns = ["hpo_id", "gene_id"]
    df["gene_id"] = pd.to_numeric(df["gene_id"], errors="coerce")
    df = df.dropna(subset=["gene_id"])
    df["gene_id"] = df["gene_id"].astype(np.int64)

    mapping: dict[str, dict[int, float]] = {}
    audit_rows = []
    for hpo, group in df.groupby("hpo_id", sort=False):
        try:
            hp = canonical_hpo(hpo)
        except ValueError:
            continue
        ids = sorted(set(int(g) for g in group["gene_id"] if int(g) in valid_gene_ids))
        if ids:
            mapping[hp] = {gid: 1.0 for gid in ids}
        audit_rows.append(
            {
                "hpo_id": hp,
                "resource_rows": int(len(group)),
                "n_distinct_genes_in_resource": int(group["gene_id"].nunique()),
                "n_genes_mapped_to_genenet": int(len(ids)),
            }
        )
    return mapping, pd.DataFrame(audit_rows)


@dataclass
class HPOGeneLookup:
    matrix: sparse.csr_matrix
    hpo_to_index: dict[str, int]
    gene_id_by_index: np.ndarray

    @property
    def n_hpo(self) -> int:
        return self.matrix.shape[0]

    @property
    def n_genes(self) -> int:
        return self.matrix.shape[1]

    def hpo_indices(self, terms: Iterable[str]) -> np.ndarray:
        return np.asarray(
            [self.hpo_to_index[t] for t in terms if t in self.hpo_to_index],
            dtype=np.int64,
        )

    def support(self, terms: Iterable[str]) -> np.ndarray:
        ids = self.hpo_indices(terms)
        if len(ids) == 0:
            return np.zeros(self.n_genes, dtype=np.float32)
        values = np.asarray(self.matrix[ids].sum(axis=0)).reshape(-1).astype(np.float32)
        return values / float(len(ids))

    def save(self, out_dir: Path) -> None:
        out_dir = Path(out_dir)
        out_dir.mkdir(parents=True, exist_ok=True)
        sparse.save_npz(out_dir / "hpo_gene_lookup.npz", self.matrix)
        pd.DataFrame(
            {"hpo_id": list(self.hpo_to_index), "hpo_index": list(self.hpo_to_index.values())}
        ).sort_values("hpo_index").to_csv(out_dir / "hpo_term_index.tsv", sep="\t", index=False)
        pd.DataFrame(
            {
                "gene_index": np.arange(self.n_genes, dtype=np.int64),
                "gene_id": self.gene_id_by_index,
            }
        ).to_csv(out_dir / "gene_index.tsv", sep="\t", index=False)

    @classmethod
    def load(cls, out_dir: Path) -> "HPOGeneLookup":
        out_dir = Path(out_dir)
        matrix = sparse.load_npz(out_dir / "hpo_gene_lookup.npz").tocsr()
        hpo_df = pd.read_csv(out_dir / "hpo_term_index.tsv", sep="\t")
        gene_df = pd.read_csv(out_dir / "gene_index.tsv", sep="\t")
        return cls(
            matrix=matrix,
            hpo_to_index=dict(zip(hpo_df["hpo_id"].astype(str), hpo_df["hpo_index"].astype(int))),
            gene_id_by_index=gene_df.sort_values("gene_index")["gene_id"].to_numpy(dtype=np.int64),
        )


def build_lookup_from_local_resource(
    phenotype_to_genes_path: Path,
    required_hpo_terms: Iterable[str],
    gene_id_by_index: np.ndarray,
) -> tuple[HPOGeneLookup, pd.DataFrame]:
    valid_gene_ids = set(int(x) for x in gene_id_by_index if int(x) > 0)
    resource, resource_audit = load_hpo_to_gene_edges(phenotype_to_genes_path, valid_gene_ids)

    hpos = sorted(set(required_hpo_terms))
    hpo_to_index = {h: i for i, h in enumerate(hpos)}
    gene_to_index = {int(g): i for i, g in enumerate(gene_id_by_index) if int(g) > 0}

    rows: list[int] = []
    cols: list[int] = []
    vals: list[float] = []
    audit_rows: list[dict] = []

    for hpo in hpos:
        genes = resource.get(hpo, {})
        for gene_id, weight in genes.items():
            rows.append(hpo_to_index[hpo])
            cols.append(gene_to_index[gene_id])
            vals.append(float(weight))
        audit_rows.append(
            {
                "hpo_id": hpo,
                "resource_hpo_found": int(hpo in resource),
                "n_genes_mapped": int(len(genes)),
            }
        )

    matrix = sparse.coo_matrix(
        (
            np.asarray(vals, dtype=np.float32),
            (np.asarray(rows, dtype=np.int64), np.asarray(cols, dtype=np.int64)),
        ),
        shape=(len(hpos), len(gene_id_by_index)),
        dtype=np.float32,
    ).tocsr()
    matrix.sum_duplicates()

    audit = pd.DataFrame(audit_rows)
    if not resource_audit.empty:
        audit = audit.merge(resource_audit, on="hpo_id", how="left")
    return HPOGeneLookup(matrix, hpo_to_index, gene_id_by_index), audit
