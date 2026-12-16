"""Tree-specific checks with synthetic bookings; no reserved test data is needed."""

from contextlib import redirect_stdout
import importlib
import io
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import joblib
import numpy as np
import pandas as pd
from sklearn.metrics import confusion_matrix, f1_score, roc_auc_score, average_precision_score
from sklearn.model_selection import StratifiedGroupKFold

from src.classification import train_decision_tree as experiment
from src.classification.model_pipelines import BookingCleanup
from src.preprocessing.classification.preprocessing import PREDICTOR_COLUMNS


def example_bookings():
    base = {
        "ArrivalDateYear": "2016", "ArrivalDateMonth": "January",
        "ArrivalDateWeekNumber": "2", "ArrivalDateDayOfMonth": "10",
        "StaysInWeekendNights": "1", "StaysInWeekNights": "2", "Adults": "2",
        "Children": "0", "Babies": "0", "Meal": "BB", "Country": "PRT",
        "MarketSegment": "Direct", "DistributionChannel": "Direct", "IsRepeatedGuest": "0",
        "PreviousCancellations": "0", "PreviousBookingsNotCanceled": "0", "ReservedRoomType": "A",
        "Agent": "NULL", "Company": "NULL", "CustomerType": "Transient",
        "RequiredCarParkingSpaces": "0", "TotalOfSpecialRequests": "0",
    }
    X = pd.DataFrame([{**base, "LeadTime": str(i // 2 + 1)} for i in range(60)], dtype=object)
    X.loc[0:1, "Country"] = " CN "
    X.loc[2, "Children"] = "NA"
    X.loc[4, "Country"] = "NULL"
    X.loc[6, "Country"] = " TMP "
    X.loc[10, ["StaysInWeekendNights", "StaysInWeekNights"]] = "0"
    X = X[PREDICTOR_COLUMNS]
    y = np.array([int(i // 2 >= 15) for i in range(len(X))])
    y[1] = 1  # Same predictors as row zero, different outcome: must stay grouped.
    cleaned = BookingCleanup().fit_transform(X)
    groups = cleaned.groupby(PREDICTOR_COLUMNS, sort=False, dropna=False).ngroup()
    cv = list(StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=42).split(cleaned, y, groups))
    fold_numbers = np.empty(len(X), dtype=int)
    for number, (_, validation) in enumerate(cv):
        fold_numbers[validation] = number
    return X, y, cv, fold_numbers


class DecisionTreeClassificationTests(unittest.TestCase):
    def test_shared_preprocessing_median_aliases_and_predictor_only_inputs(self):
        X, y, _, _ = example_bookings()
        X["Children"] = "2"
        X.loc[0, "Children"] = None
        model = experiment.build_tree_pipeline().fit(X, y)
        cleaned = model.named_steps["cleanup"].transform(X)
        self.assertEqual(cleaned.loc[0, "Country"], "CHN")
        self.assertEqual(cleaned.loc[6, "Country"], "TLS")
        self.assertTrue(pd.isna(cleaned.loc[0, "Children"]))
        self.assertEqual(cleaned.loc[0, "Company"], "NotApplicable")
        preprocessor = model.named_steps["preprocessor"]
        numeric = preprocessor.named_transformers_["numeric"]
        columns = next(cols for name, _, cols in preprocessor.transformers_ if name == "numeric")
        self.assertEqual(numeric.named_steps["imputer"].statistics_[list(columns).index("Children")], 2)
        self.assertNotIn("scaler", numeric.named_steps)
        self.assertNotIn("reduction", model.named_steps)
        before = numeric.named_steps["imputer"].statistics_.copy()
        raw = X.iloc[:2].copy()
        raw["Children"], raw["Country"] = None, "NA"
        self.assertEqual(model.named_steps["cleanup"].transform(raw).Country.tolist(), ["NA", "NA"])
        np.testing.assert_allclose(model.predict_proba(raw).sum(axis=1), 1)
        np.testing.assert_array_equal(before, numeric.named_steps["imputer"].statistics_)
        self.assertNotIn("IsCanceled", model.named_steps["cleanup"].feature_names_in_)
        self.assertTrue(set(experiment.PARAM_GRID).issubset(model.get_params()))
        self.assertEqual(len(list(experiment.ParameterGrid(experiment.PARAM_GRID))), 24)

    def test_probability_tie_uses_estimator_default_class_zero(self):
        X, _, _, _ = example_bookings()
        repeated = pd.concat([X.iloc[[0]], X.iloc[[0]]], ignore_index=True)
        model = experiment.build_tree_pipeline().fit(repeated, [0, 1])
        np.testing.assert_allclose(model.predict_proba(repeated), .5)
        np.testing.assert_array_equal(model.predict(repeated), [0, 0])

    def test_folds_keep_matching_inputs_together_and_reject_contamination(self):
        X, y, cv, numbers = example_bookings()
        clean = BookingCleanup().fit_transform(X)
        groups = experiment.validate_folds(clean, y, cv, numbers)
        self.assertEqual(groups[0], groups[1])
        self.assertEqual(numbers[0], numbers[1])
        corrupted = clean.copy()
        training, validation = cv[0]
        corrupted.iloc[validation[0]] = clean.iloc[training[0]]
        with self.assertRaisesRegex(ValueError, "Matching cleaned predictors"):
            experiment.validate_folds(corrupted, y, cv, numbers)

    def test_full_small_experiment_metrics_and_artifact_contract(self):
        X, y, cv, numbers = example_bookings()
        before = X.copy(deep=True)
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            output, artifacts = root / "reports", root / "artifacts"
            with (
                patch.object(experiment.evaluation, "ROOT", root),
                patch.object(experiment.evaluation, "DATA", root / "absent_training.csv"),
                patch.object(experiment.evaluation, "OLD", root / "absent_historical"),
                patch.object(experiment.evaluation, "load_development", side_effect=AssertionError("Unexpected dataset load")),
                patch("pandas.read_csv", side_effect=AssertionError("Unexpected CSV read")),
                patch("subprocess.check_output", return_value="synthetic-test"),
                patch.object(experiment.evaluation, "plot_oof"),
                patch.object(experiment, "save_tree_reports"),
                redirect_stdout(io.StringIO()),
            ):
                results = experiment.run_experiment(
                    X, y, cv, numbers, output, artifacts,
                    param_grid={"model__max_depth": [2, None]}, n_jobs=1,
                )
            pd.testing.assert_frame_equal(X, before)
            manifest = json.loads((output / "run_manifest.json").read_text())
            self.assertEqual(manifest["status"], "complete")
            self.assertFalse(manifest["test_data_used"])
            self.assertEqual(manifest["training_rows"], 60)  # Zero-night row is retained.
            self.assertEqual(manifest["positive_class"], 1)
            self.assertEqual(manifest["fold_std_ddof"], 0)
            for status in ("baseline", "tuned"):
                row = results.loc[results.status.eq(status)].iloc[0]
                fold_metrics = pd.read_csv(output / status / "fold_metrics.csv")
                predictions = pd.read_csv(output / status / "oof_predictions.csv")
                self.assertEqual(len(predictions), len(X))
                self.assertEqual(predictions.row_index.nunique(), len(X))
                np.testing.assert_array_equal(predictions.actual, y)
                np.testing.assert_array_equal(predictions.fold, numbers)
                self.assertAlmostEqual(row.val_f1_mean, fold_metrics.val_f1.mean())
                self.assertAlmostEqual(row.val_f1_std, fold_metrics.val_f1.std(ddof=0))
                self.assertAlmostEqual(row.oof_f1, f1_score(y, predictions.predicted))
                self.assertAlmostEqual(row.oof_roc_auc, roc_auc_score(y, predictions.probability_canceled))
                self.assertAlmostEqual(row.oof_average_precision, average_precision_score(y, predictions.probability_canceled))
                matrix = pd.read_csv(output / status / "confusion_matrix.csv", index_col=0)
                np.testing.assert_array_equal(matrix.to_numpy(), confusion_matrix(y, predictions.predicted, labels=[0, 1]))
                loaded = joblib.load(artifacts / f"dt_{status}.joblib")
                np.testing.assert_allclose(loaded.predict_proba(X.iloc[:2]).sum(axis=1), 1)
                self.assertTrue(manifest["inference_checks"][status]["raw_and_canonical_predictions_match"])
            self.assertGreaterEqual(results.iloc[1].val_f1_mean + 1e-12, results.iloc[0].val_f1_mean)

    def test_import_and_help_do_not_train_or_load_project_data(self):
        with (
            patch("pandas.read_csv", side_effect=AssertionError("CSV read during import/help")),
            patch.object(experiment.evaluation, "load_development", side_effect=AssertionError("Load during import/help")),
            patch("sklearn.model_selection.GridSearchCV.fit", side_effect=AssertionError("Fit during import/help")),
            patch("pathlib.Path.mkdir", side_effect=AssertionError("Write during import/help")),
            patch("joblib.dump", side_effect=AssertionError("Artifact write during import/help")),
            redirect_stdout(io.StringIO()),
        ):
            importlib.reload(experiment)
            with patch("sys.argv", ["train_decision_tree.py", "--help"]):
                with self.assertRaises(SystemExit) as caught:
                    experiment.main()
            self.assertEqual(caught.exception.code, 0)


if __name__ == "__main__":
    unittest.main()
