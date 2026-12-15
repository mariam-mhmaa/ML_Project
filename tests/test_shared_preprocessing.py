"""Shared child-count semantics, training-only statistics, and serialization."""

import pickle
import unittest

import numpy as np
import pandas as pd
from sklearn.base import clone

from src.preprocessing.shared import TrainingMedianImputer, parse_child_counts


class SharedChildImputationTests(unittest.TestCase):
    def test_markers_preserve_unknowns_and_real_zero(self):
        values = pd.Series(["0", " 2 ", "NA", "NULL", "", None, pd.NA, np.nan])
        parsed = parse_child_counts(values)
        self.assertEqual(parsed.iloc[:2].tolist(), [0.0, 2.0])
        self.assertTrue(parsed.iloc[2:].isna().all())

    def test_invalid_observed_counts_are_rejected(self):
        for value in ["-1", "0.5", "inf", "-inf", "not-a-count"]:
            with self.subTest(value=value), self.assertRaises(ValueError):
                parse_child_counts(pd.Series([value]))

    def test_validation_reuses_training_median_and_preserves_input(self):
        train = pd.DataFrame({"Children": [0.0, 2.0, 2.0, np.nan]})
        original = train.copy(deep=True)
        imputer = clone(TrainingMedianImputer()).fit(train)
        validation = pd.DataFrame({"Children": [np.nan, 100.0]})
        self.assertEqual(imputer.statistics_[0], 2.0)
        np.testing.assert_array_equal(imputer.transform(validation)[:, 0], [2.0, 100.0])
        self.assertEqual(imputer.statistics_[0], 2.0)
        pd.testing.assert_frame_equal(train, original)
        reloaded = pickle.loads(pickle.dumps(imputer))
        np.testing.assert_array_equal(reloaded.transform(validation), imputer.transform(validation))

    def test_entirely_missing_training_column_fails_without_inventing_a_value(self):
        with self.assertRaisesRegex(ValueError, "entirely missing"):
            TrainingMedianImputer().fit(pd.DataFrame({"Children": [np.nan, np.nan]}))


if __name__ == "__main__":
    unittest.main()
