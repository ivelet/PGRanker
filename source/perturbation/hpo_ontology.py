"""Small dependency-free HPO OBO reader used by perturbation experiments."""
from __future__ import annotations

from collections import defaultdict, deque
from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True)
class HPOTerm:
    term_id: str
    name: str
    parents: tuple[str, ...]
    obsolete: bool = False


class HPOOntology:
    def __init__(self, terms: dict[str, HPOTerm], alt_ids: dict[str, str]):
        self.terms = terms
        self.alt_ids = alt_ids
        self.parents = {term: value.parents for term, value in terms.items()}
        children: dict[str, set[str]] = defaultdict(set)
        for child, parents in self.parents.items():
            for parent in parents:
                children[parent].add(child)
        self.children = {key: frozenset(value) for key, value in children.items()}
        self._ancestors: dict[str, frozenset[str]] = {}
        self.depth = self._compute_depths()

    @classmethod
    def from_obo(cls, path: str | Path) -> "HPOOntology":
        terms: dict[str, HPOTerm] = {}
        alt_ids: dict[str, str] = {}
        for block in Path(path).read_text().split("\n\n"):
            lines = block.splitlines()
            if not lines or lines[0].strip() != "[Term]":
                continue
            fields: dict[str, list[str]] = defaultdict(list)
            for line in lines[1:]:
                if ": " not in line:
                    continue
                key, value = line.split(": ", 1)
                fields[key].append(value.strip())
            ids = fields.get("id", [])
            if not ids or not ids[0].startswith("HP:"):
                continue
            term_id = ids[0]
            parents = tuple(
                value.split(" ! ", 1)[0].strip()
                for value in fields.get("is_a", [])
                if value.startswith("HP:")
            )
            obsolete = "true" in fields.get("is_obsolete", [])
            terms[term_id] = HPOTerm(
                term_id=term_id,
                name=fields.get("name", [""])[0],
                parents=parents,
                obsolete=obsolete,
            )
            for alt_id in fields.get("alt_id", []):
                if alt_id.startswith("HP:"):
                    alt_ids[alt_id] = term_id
        if "HP:0000001" not in terms:
            raise ValueError(f"{path} does not contain the HPO root HP:0000001")
        return cls(terms, alt_ids)

    def canonical(self, term: str) -> str | None:
        term = self.alt_ids.get(term, term)
        value = self.terms.get(term)
        return term if value is not None and not value.obsolete else None

    def _compute_depths(self) -> dict[str, int]:
        root = "HP:0000001"
        depth = {root: 0}
        queue = deque([root])
        while queue:
            parent = queue.popleft()
            for child in self.children.get(parent, ()):
                candidate = depth[parent] + 1
                if candidate > depth.get(child, -1):
                    depth[child] = candidate
                    queue.append(child)
        return depth

    def primary_parent(self, term: str) -> str | None:
        """Choose the most specific direct parent; break ties by HPO identifier."""
        candidates = [p for p in self.parents.get(term, ()) if p != "HP:0000001"]
        if not candidates:
            return None
        return sorted(candidates, key=lambda p: (-self.depth.get(p, -1), p))[0]

    def ancestor_at(self, term: str, steps: int) -> str:
        current = self.canonical(term)
        if current is None:
            raise ValueError(f"unknown or obsolete HPO term without a replacement: {term}")
        for _ in range(steps):
            parent = self.primary_parent(current)
            if parent is None:
                break
            current = parent
        return current

    def ancestors(self, term: str) -> frozenset[str]:
        canonical = self.canonical(term)
        if canonical is None:
            return frozenset()
        term = canonical
        cached = self._ancestors.get(term)
        if cached is not None:
            return cached
        found: set[str] = set()
        stack = list(self.parents.get(term, ()))
        while stack:
            current = stack.pop()
            if current in found:
                continue
            found.add(current)
            stack.extend(self.parents.get(current, ()))
        result = frozenset(found)
        self._ancestors[term] = result
        return result

    def related(self, first: str, second: str) -> bool:
        first = self.canonical(first)
        second = self.canonical(second)
        if first is None or second is None:
            return False
        return (
            first == second
            or first in self.ancestors(second)
            or second in self.ancestors(first)
        )

    def active_terms(self) -> list[str]:
        return sorted(
            term for term, value in self.terms.items()
            if not value.obsolete and term != "HP:0000001" and term in self.depth
        )
