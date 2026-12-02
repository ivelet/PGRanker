"""Canonical rank cutoffs used by every ranking experiment.

Recall@K curves are evaluated at every integer K from 1 through 100.  A small
subset may still be selected for compact manuscript tables, but never for a
curve spanning the full interval.
"""
from __future__ import annotations

RECALL_KS = tuple(range(1, 101))
RECALL_KS_CSV = ",".join(map(str, RECALL_KS))
REPORT_KS = (1, 5, 10, 20, 50, 100)


def require_complete_recall_grid(values: list[int] | tuple[int, ...]) -> None:
    observed = tuple(sorted(set(int(value) for value in values)))
    if observed != RECALL_KS:
        missing = sorted(set(RECALL_KS) - set(observed))
        extra = sorted(set(observed) - set(RECALL_KS))
        raise ValueError(
            "Recall@K curve requires every integer cutoff from 1 through 100; "
            f"missing={missing[:10]}{'...' if len(missing) > 10 else ''}, extra={extra}"
        )

