"""Comparison input validation and descriptive population access boundaries."""

import unittest
from unittest.mock import patch

import pandas as pd

from src.clustering.common import align_labels, cross_partition_collisions
from src.clustering.completion import descriptive


class ClusteringInterfaceTests(unittest.TestCase):
    def test_full_rows_are_never_requested_without_matching_freeze(self):
        with (
            patch("src.clustering.completion.verify_freeze", side_effect=ValueError("Freeze changed")),
            patch("src.clustering.completion.read_descriptive_bookings") as read,
            patch("src.clustering.completion.open_population") as population,
        ):
            with self.assertRaisesRegex(ValueError, "Freeze changed"):
                descriptive(restore=True)
            read.assert_not_called()
            population.assert_not_called()

    def test_exact_encoded_aliases_count_repeated_evaluation_rows_once_each(self):
        fitting = pd.DataFrame([[0., 1.], [0., 1.], [2., 3.]])
        evaluation = pd.DataFrame([[2., 3.], [2., 3.], [0., 1.000001], [4., 5.]])
        self.assertEqual(cross_partition_collisions(fitting, evaluation), 2)

    def test_comparison_requires_complete_booking_coverage_and_aligns_labels(self):
        labels = pd.DataFrame({"booking_id": ["h2-two", "h2-one"], "cluster": [4, 2]})
        self.assertEqual(align_labels(labels, ["h2-one", "h2-two"]).tolist(), [2, 4])
        with self.assertRaisesRegex(ValueError, "complete frozen validation cohort"):
            align_labels(labels, ["h2-one", "h2-three"])


if __name__ == "__main__":
    unittest.main()
