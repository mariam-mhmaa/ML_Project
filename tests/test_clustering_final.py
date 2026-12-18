import unittest
from unittest.mock import Mock, patch

import numpy as np
import pandas as pd

from src.clustering.final_cli import align_labels
from src.clustering.final_diagnostics import BLOCKS, shuffle_blocks
from src.clustering.final_evaluation import analytical_partitions, exact_collision_mask


class FinalClusteringContractTests(unittest.TestCase):
    def test_holdout_rows_are_never_requested_without_matching_freeze(self):
        population = Mock()
        with patch("src.clustering.final_evaluation.verify_freeze", return_value={"freeze": 1}):
            with self.assertRaisesRegex(ValueError, "authentication"):
                next(analytical_partitions(population, {"freeze": 2}))
        population._load_rows.assert_not_called()
        population.load_development.assert_not_called()

    def test_exact_encoded_aliases_detect_repeated_eval_rows_only(self):
        fitting = np.array([[0., 1.], [0., 1.], [2., 3.]])
        evaluation = np.array([[2., 3.], [2., 3.], [0., 1.000001], [4., 5.]])
        np.testing.assert_array_equal(exact_collision_mask(fitting, evaluation), [True, True, False, False])

    def test_comparison_requires_exact_booking_coverage_and_aligns_labels(self):
        labels = pd.DataFrame({"booking_id": ["h2-two", "h2-one"], "cluster": [4, 2]})
        self.assertEqual(align_labels(labels, ["h2-one", "h2-two"]).tolist(), [2, 4])
        with self.assertRaisesRegex(ValueError, "complete frozen validation cohort"):
            align_labels(labels, ["h2-one", "h2-three"])

    def test_permutation_preserves_every_block_joint_distribution(self):
        data = pd.DataFrame({column: [f"{column}-{i}" for i in range(12)] for block in BLOCKS for column in block})
        shuffled = shuffle_blocks(data, 47)
        self.assertFalse(shuffled.equals(data))
        for block in BLOCKS:
            columns = list(block)
            self.assertCountEqual(list(data[columns].itertuples(index=False)),
                                  list(shuffled[columns].itertuples(index=False)))


if __name__ == "__main__":
    unittest.main()
