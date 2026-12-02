"""Protect seed aggregation and deterministic case-level sampling semantics."""
import unittest

import numpy as np
import pandas as pd

from source.plot.build_manuscript_table1 import KS, percentile_intervals, summarize, validate_predictions


def prediction(ranks, case_ids=("c", "a", "b")):
    ranks = pd.Series(ranks, dtype=float)
    return pd.DataFrame({
        "case_id": case_ids, "causal_gene_rank": ranks,
        "reciprocal_rank": (1 / ranks).fillna(0),
        **{f"hit_at_{k}": ranks.le(k).astype(int) for k in KS},
    })


class Table1Tests(unittest.TestCase):
    def test_seed_metrics_are_not_metrics_of_mean_ranks(self):
        frames = [validate_predictions(prediction(r), "causal_gene_rank")
                  for r in ([1, 2, 100], [100, 1, 2], [2, 100, 1])]
        metrics, cases = summarize(frames)
        self.assertEqual(metrics["Median rank"], 2)
        self.assertAlmostEqual(metrics["MRR"], (1 + .5 + .01) / 3)
        np.testing.assert_allclose(cases[:, 1], 1 / 3)  # Recall@1, not hits of mean rank

    def test_misses_remain_in_denominator_and_median(self):
        metrics, _ = summarize([validate_predictions(prediction([1, np.nan, np.nan]), "causal_gene_rank")])
        self.assertEqual(metrics["Median rank"], 21593)
        self.assertAlmostEqual(metrics["MRR"], 1 / 3)

    def test_row_order_cannot_change_bootstrap(self):
        f = prediction([1, 12, 100])
        _, a = summarize([validate_predictions(f, "causal_gene_rank")])
        _, b = summarize([validate_predictions(f.iloc[::-1], "causal_gene_rank")])
        np.testing.assert_array_equal(percentile_intervals(a), percentile_intervals(b))

    def test_mismatched_cases_are_rejected(self):
        a = validate_predictions(prediction([1, 2, 3]), "causal_gene_rank")
        b = validate_predictions(prediction([1, 2, 3], ("a", "b", "different")), "causal_gene_rank")
        with self.assertRaisesRegex(ValueError, "identical case sets"):
            summarize([a, b])

    def test_external_rank_above_pgr_universe_is_valid(self):
        validate_predictions(prediction([1, 30000, np.nan]), "causal_gene_rank")


if __name__ == "__main__":
    unittest.main()
