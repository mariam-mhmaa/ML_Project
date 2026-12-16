"""Small synthetic checks, independent of precomputed hotel results."""
import unittest

import numpy as np
import pandas as pd
from sklearn.metrics import adjusted_rand_score, silhouette_score

from src.clustering.hierarchical import BASELINE, METHODS, evaluate, select_best
from src.clustering.run_hierarchical import audit
from src.preprocessing.clustering.preprocessing import (
    SOURCE_FEATURES, LEAKAGE_EXCLUSIONS, FOCUS_EXCLUSIONS, ClusteringFeatureBuilder,
)


class HierarchicalTests(unittest.TestCase):
    def test_inputs_and_audit(self):
        columns = SOURCE_FEATURES + list(LEAKAGE_EXCLUSIONS) + list(FOCUS_EXCLUSIONS)
        self.assertEqual(len(audit(columns)), 31)
        with self.assertRaises(ValueError):
            audit(columns + ["unknown"])
        data = pd.DataFrame(1, index=range(5), columns=columns)
        data.loc[0, "Children"] = np.nan
        builder = ClusteringFeatureBuilder().fit(data)
        original = builder.transform(data)
        data[list(LEAKAGE_EXCLUSIONS)] = 0
        pd.testing.assert_frame_equal(original, builder.transform(data))
        self.assertEqual(original.loc[0, "TotalGuests"], 3)

    def test_search(self):
        x = np.random.default_rng(4).normal(size=(60, 8))
        scores, trees, labels = evaluate(x)
        self.assertEqual(len(trees), 7)
        self.assertNotIn(("ward", "manhattan"), METHODS)
        self.assertEqual(len(labels), 63)
        for key, y in labels.items():
            self.assertEqual(len(set(y)), key[2])
        row = scores.query("linkage == 'ward' and k == 4").iloc[0]
        self.assertAlmostEqual(row.silhouette, silhouette_score(x, labels[BASELINE]))
        repeat, _, again = evaluate(x)
        np.testing.assert_allclose(scores.stability_ari, repeat.stability_ari)
        self.assertEqual(adjusted_rand_score(labels[BASELINE], again[BASELINE]), 1)

    def test_selection(self):
        frame = pd.DataFrame(dict(min_share=[.001, .01, .2], silhouette=[.99, .6, .6],
                                  stability_ari=[1, .9, .5], davies_bouldin=[1, 1, 1], k=[2, 3, 4]))
        self.assertEqual(select_best(frame).k, 3)
        with self.assertRaises(ValueError):
            select_best(frame.iloc[:1])
