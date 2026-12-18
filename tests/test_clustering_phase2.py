"""Verify Phase 2 reference, scoring cache, collision and stability contracts."""

import json
import unittest

import numpy as np
import pandas as pd
from scipy.spatial.distance import cdist

from src.clustering.evaluation import internal_metrics
from src.clustering.experiments import CONFIG
from src.clustering.kmeans_batch import cross_partition_collisions
from src.clustering.phase2_stability import cluster_alignment, group_subsample
from src.preprocessing.clustering.phase2_features import no_history_reference, variants


class Phase2Tests(unittest.TestCase):
    def test_frozen_sensitivity_differs_only_in_history_and_weights(self):
        config = json.loads(CONFIG.read_text(encoding="utf-8"))["reference"]
        sensitivity = no_history_reference(config)
        self.assertEqual(sensitivity["features"], [
            feature for feature in config["features"] if feature["name"] != "HasRecordedHistory"
        ])
        self.assertEqual(set(config["group_weights"].values()), {.2})
        self.assertEqual(set(sensitivity["group_weights"].values()), {.25})
        self.assertNotIn("history", sensitivity["group_weights"])

    def test_feature_contrasts_preserve_source_config_and_avoid_duplicate_names(self):
        config = json.loads(CONFIG.read_text(encoding="utf-8"))["baseline"]
        before = json.dumps(config)
        options = variants(config)
        self.assertEqual(json.dumps(config), before)
        for name, candidate in options.items():
            with self.subTest(name=name):
                columns = [spec["name"] for spec in candidate["features"]]
                self.assertEqual(len(columns), len(set(columns)))
        self.assertNotIn("MarketSegment", [spec["name"] for spec in options["channel_instead"]["features"]])

    def test_euclidean_cache_matches_direct_metric_and_checks_ids(self):
        rows = pd.DataFrame([[0, 0], [1, 1], [6, 7], [5, 5]], index=list("abcd"))
        labels = pd.Series([0, 0, 1, 1], index=rows.index)
        distances = pd.DataFrame(cdist(rows, rows), index=rows.index, columns=rows.index)
        direct, _ = internal_metrics(rows, labels, rows.index, population="p", space="s")
        cached, _ = internal_metrics(rows, labels, rows.index, population="p", space="s", panel_distances=distances)
        np.testing.assert_allclose([row["value"] for row in direct], [row["value"] for row in cached], atol=1e-12)
        with self.assertRaisesRegex(ValueError, "panel IDs"):
            internal_metrics(rows, labels, rows.index, population="p", space="s", panel_distances=distances.iloc[::-1])

    def test_collision_counts_validation_rows_only_once(self):
        fit = pd.DataFrame({"a": [1., 1., 2.], "b": [0., 0., 1.]})
        validation = pd.DataFrame({"a": [1., 1., 2.], "b": [0., 0., 1.000001]})
        self.assertEqual(cross_partition_collisions(fit, validation), 2)

    def test_stability_matches_permutations_and_preserves_whole_groups(self):
        base = pd.Series([0, 0, 1, 2, 2, 3], index=list("abcdef"))
        permuted = base.map({0: 7, 1: 8, 2: 6, 3: 5})
        matches = cluster_alignment(base, permuted)
        self.assertEqual([match["jaccard"] for match in matches], [1] * 4)
        merged = base.replace({3: 1})
        self.assertEqual(sum(match["other"] is None for match in cluster_alignment(base, merged)), 1)
        fit = pd.DataFrame({"a": [1, 2, 3, 4, 5, 6]}, index=base.index)
        lineage = pd.DataFrame({"group_id": base})
        sampled = group_subsample(fit, lineage, 12)
        pd.testing.assert_frame_equal(sampled, group_subsample(fit, lineage, 12))
        for _, group in lineage.groupby("group_id"):
            self.assertIn(group.index.isin(sampled.index).sum(), [0, len(group)])
