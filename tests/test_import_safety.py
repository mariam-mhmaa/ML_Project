"""Importing reusable scripts must not train or write project outputs."""

import importlib
import unittest
from unittest.mock import patch

import matplotlib.pyplot  # Initialize library imports before the I/O guards.
import pandas


class ImportSafetyTests(unittest.TestCase):
    def test_scripts_have_no_data_or_training_side_effects_on_import(self):
        with (
            patch("pandas.read_csv", side_effect=AssertionError("CSV read during import")),
            patch("pandas.DataFrame.to_csv", side_effect=AssertionError("CSV write during import")),
            patch("sklearn.model_selection.GridSearchCV.fit", side_effect=AssertionError("Training during import")),
            patch("joblib.dump", side_effect=AssertionError("Artifact write during import")),
            patch("matplotlib.figure.Figure.savefig", side_effect=AssertionError("Plot write during import")),
            patch("pathlib.Path.mkdir", side_effect=AssertionError("Directory write during import")),
        ):
            for module_name in (
                "src.regression.ridge_random_forest",
                "src.preprocessing.split_data",
                "src.data.statistics_plots",
            ):
                with self.subTest(module=module_name):
                    module = importlib.import_module(module_name)
                    importlib.reload(module)
                    self.assertTrue(callable(module.main))


if __name__ == "__main__":
    unittest.main()
