"""Phase 1 tests for aligned metrics, original-unit profiles and run history."""

from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.metrics import calinski_harabasz_score, davies_bouldin_score, silhouette_score
from sklearn.mixture import GaussianMixture
from threadpoolctl import threadpool_limits

from src.clustering.evaluation import (
    compare_values, distance_contributions, internal_metrics, membership_uncertainty, model_metrics,
    partition_agreement, prepared_frame, validate_probabilities,
)
from src.clustering.profiles import booking_profiles, distinctive_characteristics
from src.clustering.registry import ExperimentRegistry
from test_clustering_preprocessing import bookings


class EvaluationTests(unittest.TestCase):
    def setUp(self):
        self.matrix = prepared_frame([[0, 0], [0, .1], [.2, 0], [4, 4], [4.2, 4], [4, 4.1]],
                                     list("abcdef"), ["first", "second"])
        self.labels = pd.Series([0, 0, 0, 1, 1, 1], index=self.matrix.index)

    def test_internal_metrics_match_sklearn_and_capture_sample_coverage(self):
        ids = list("abde")
        records, coverage = internal_metrics(self.matrix, self.labels, ids, population="v/validation", space="reference/1")
        self.assertAlmostEqual(records[0]["value"], silhouette_score(self.matrix.loc[ids], self.labels.loc[ids]))
        self.assertAlmostEqual(records[1]["value"], davies_bouldin_score(self.matrix, self.labels))
        self.assertAlmostEqual(records[2]["value"], calinski_harabasz_score(self.matrix, self.labels))
        self.assertEqual([row["rows"] for row in records], [4, 6, 6])
        self.assertEqual([row["panel_count"] for row in coverage], [2, 2])
        self.assertEqual(compare_values(records[0], records[0]), 0)
        for key in ("population", "space", "ids_sha256", "metric"):
            with self.subTest(key=key), self.assertRaisesRegex(ValueError, key):
                compare_values(records[0], dict(records[0], **{key: "different"}))
        with self.assertRaisesRegex(ValueError, "ordered"):
            internal_metrics(self.matrix, self.labels.iloc[::-1], ids, population="v", space="s")
        collapsed = self.labels.copy()
        collapsed.iloc[-1] = 2
        scores, coverage = internal_metrics(self.matrix, collapsed, ids, population="v", space="s")
        self.assertIsNone(scores[0]["value"])
        self.assertIn("omits", scores[0]["reason"])
        self.assertEqual(coverage[-1]["panel_count"], 0)

    def test_algorithm_metrics_record_correct_scope_and_values(self):
        with threadpool_limits(limits=1):
            kmeans = KMeans(n_clusters=2, n_init=1, random_state=22).fit(self.matrix.to_numpy())
            gmm = GaussianMixture(n_components=2, covariance_type="diag", random_state=22).fit(self.matrix.to_numpy())
        evaluation = self.matrix.iloc[1:]
        km = model_metrics(kmeans, "kmeans", self.matrix, evaluation,
                           fit_population="fit", evaluation_population="validation", space="native")
        self.assertEqual(km[0]["value"], kmeans.inertia_)
        self.assertEqual(km[0]["population"], "fit")
        gm = model_metrics(gmm, "gmm", self.matrix, evaluation,
                           fit_population="fit", evaluation_population="validation", space="native")
        self.assertAlmostEqual(gm[0]["value"], gmm.aic(self.matrix.to_numpy()))
        self.assertAlmostEqual(gm[1]["value"], gmm.bic(self.matrix.to_numpy()))
        self.assertAlmostEqual(gm[-1]["value"], gmm.score(evaluation.to_numpy()))
        self.assertEqual(gm[-1]["population"], "validation")
        self.assertEqual(partition_agreement(self.labels, self.labels.map({0: 1, 1: 0})), 1)

    def test_probability_invariants_and_uncertainty(self):
        probabilities = pd.DataFrame([[1, 0], [.7, .3], [.5, .5], [.4, .6], [0, 1], [.2, .8]],
                                     index=self.labels.index)
        validate_probabilities(probabilities, self.labels)
        per_booking, summary = membership_uncertainty(probabilities)
        self.assertEqual(per_booking.iloc[0].normalized_entropy, 0)
        self.assertAlmostEqual(per_booking.iloc[2].normalized_entropy, 1)
        self.assertAlmostEqual(sum(summary["effective_component_membership"].values()), len(self.labels))
        with self.assertRaises(ValueError):
            validate_probabilities(probabilities * .9)
        with self.assertRaises(ValueError):
            validate_probabilities(probabilities, 1 - self.labels)

    def test_distance_contributions_are_reproducible(self):
        columns = [{"name": "first", "position": 0, "group": "booking"},
                   {"name": "second", "position": 1, "group": "stay"}]
        first = distance_contributions(self.matrix, columns, pairs=200, seed=5)
        self.assertEqual(first, distance_contributions(self.matrix, columns, pairs=200, seed=5))
        self.assertAlmostEqual(sum(group["share_of_total_mean"] for group in first), 1)


class ProfileTests(unittest.TestCase):
    def test_hard_and_weighted_profiles_and_outcome_independence(self):
        source = bookings(4)
        source.loc["b-0", "Children"] = ""
        labels = pd.Series([0, 0, 1, 1], index=source.index)
        probs = pd.DataFrame([[1, 0], [.6, .4], [.2, .8], [.1, .9]], index=source.index)
        result = booking_profiles(source, labels, probs)
        numeric = result[(result.field == "LeadTime") & (result.statistic == "mean") & (result.cluster == 0)]
        self.assertAlmostEqual(numeric.loc[numeric.assignment.eq("hard"), "value"].iloc[0], 3.5)
        self.assertAlmostEqual(numeric.loc[numeric.assignment.eq("responsibility"), "value"].iloc[0], 9.1 / 1.9)
        children = result[(result.field == "Children") & (result.statistic == "missing_share")
                          & (result.assignment == "hard") & (result.cluster == 0)]
        self.assertAlmostEqual(children.value.iloc[0], .5)
        changed = source.assign(IsCanceled="Other", ADR="99999", ReservationStatus="No-Show")
        pd.testing.assert_frame_equal(result, booking_profiles(changed, labels, probs))
        self.assertGreater(len(distinctive_characteristics(result, minimum_support=0)), 0)
        self.assertNotIn("ADR", result.field.tolist())


class RegistryTests(unittest.TestCase):
    def test_terminal_events_are_preserved_and_replacements_link(self):
        with TemporaryDirectory() as folder:
            location = Path(folder) / "registry.sqlite3"
            registry = ExperimentRegistry(location)
            original = registry.start({"algorithm": "kmeans", "hypothesis": "fixture"})
            registry.transition(original, "failed", {"error": "fixture failure"})
            corrected = registry.start({"algorithm": "kmeans", "rerun_of": original})
            registry.transition(corrected, "completed", {"scores": [1]})
            registry.transition(original, "invalidated", {"reason": "Fixture fix", "replacement_run_id": corrected})
            self.assertEqual([event["status"] for event in registry.history(original)["events"]],
                             ["running", "failed", "invalidated"])
            self.assertEqual(registry.history(corrected)["configuration"]["rerun_of"], original)
            self.assertEqual(ExperimentRegistry(location).run_ids(), [original, corrected])
            with self.assertRaises(ValueError):
                registry.transition(corrected, "completed", {"scores": [2]})
            stopped = registry.start({"algorithm": "gmm"})
            registry.transition(stopped, "interrupted", {"reason": "Fixture interruption"})
            self.assertEqual(registry.history(stopped)["events"][-1]["status"], "interrupted")


if __name__ == "__main__":
    unittest.main()
