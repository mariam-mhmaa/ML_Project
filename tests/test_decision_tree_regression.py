"""Check the tree experiment with small synthetic bookings, never the real test set."""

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

from src.preprocessing.regression.preprocessing import PREDICTOR_COLUMNS, prepare_training_frame
from src.regression import train_decision_tree as experiment


def example_bookings():
    defaults = {
        "IsCanceled": "0", "ArrivalDateYear": "2016", "ArrivalDateMonth": "January",
        "ArrivalDateWeekNumber": "2", "ArrivalDateDayOfMonth": "10",
        "StaysInWeekendNights": "1", "StaysInWeekNights": "2",
        "Adults": "2", "Children": "0", "Babies": "0", "Meal": "BB",
        "Country": "PRT", "MarketSegment": "Direct", "DistributionChannel": "Direct",
        "IsRepeatedGuest": "0", "PreviousCancellations": "0",
        "PreviousBookingsNotCanceled": "0", "ReservedRoomType": "A", "AssignedRoomType": "A",
        "BookingChanges": "0", "DepositType": "No Deposit", "Agent": "NULL", "Company": "NULL",
        "DaysInWaitingList": "0", "CustomerType": "Transient",
        "RequiredCarParkingSpaces": "0", "TotalOfSpecialRequests": "0",
        "ReservationStatus": "Check-Out", "ReservationStatusDate": "2016-01-13",
    }
    raw = pd.DataFrame([{**defaults, "LeadTime": str(i + 1), "ADR": str(50 + 2 * i)} for i in range(30)])
    raw.loc[1, PREDICTOR_COLUMNS] = raw.loc[0, PREDICTOR_COLUMNS]  # Same inputs, different ADR.
    raw.loc[2, "Children"] = "NA"
    raw.loc[3, "Country"] = "NULL"
    raw.loc[4, "ADR"] = "0"  # Valid zero rate with positive nights.
    raw.loc[5, ["StaysInWeekendNights", "StaysInWeekNights"]] = "0"
    return raw


class DecisionTreeExperimentTests(unittest.TestCase):
    def test_folds_match_existing_protocol_and_keep_matching_inputs_together(self):
        frame, _ = prepare_training_frame(example_bookings())
        X, y = frame[PREDICTOR_COLUMNS], frame.ADR
        groups, folds = experiment.make_folds(X, y)
        self.assertEqual(groups[0], groups[1])
        changed_groups, changed_folds = experiment.make_folds(X, y + 1000)
        np.testing.assert_array_equal(groups, changed_groups)
        for (training, validation), (other_training, other_validation) in zip(folds, changed_folds):
            self.assertFalse(set(groups[training]) & set(groups[validation]))
            np.testing.assert_array_equal(training, other_training)
            np.testing.assert_array_equal(validation, other_validation)

    def test_small_experiment_saves_complete_predictors_and_consistent_scores(self):
        raw = example_bookings()
        before = raw.copy(deep=True)
        with tempfile.TemporaryDirectory() as folder:
            output, artifacts = Path(folder) / "reports", Path(folder) / "artifacts"
            with (
                patch("pandas.read_csv", side_effect=AssertionError("Unexpected dataset read")),
                patch.object(experiment, "load_training_frame", side_effect=AssertionError("Unexpected dataset load")),
                redirect_stdout(io.StringIO()),
            ):
                results = experiment.run_experiment(
                    raw, output, artifacts,
                    param_grid={"model__max_depth": [2], "model__min_samples_leaf": [2]},
                    make_plots=False,
                )
            pd.testing.assert_frame_equal(raw, before)
            metadata = json.loads((output / "experiment_metadata.json").read_text())
            self.assertFalse(metadata["test_data_used"])
            self.assertEqual(metadata["eligible_training_rows"], 29)
            self.assertEqual(metadata["excluded_zero_night_rows"], 1)
            self.assertEqual(metadata["fold_std_ddof"], 0)
            predictions = pd.read_csv(output / "validation_predictions.csv")
            folds = pd.read_csv(output / "cv_fold_metrics.csv")
            self.assertNotIn(6, predictions.shared_train_record_number.tolist())
            self.assertIn(0, predictions.actual_adr.tolist())
            for status in ("baseline", "tuned"):
                subset = predictions.loc[predictions.status.eq(status)]
                self.assertEqual(subset.shared_train_record_number.nunique(), 29)
                self.assertEqual(len(subset), 29)
                validation = folds.loc[folds.status.eq(status) & folds.split.eq("validation")]
                result = results.loc[results.status.eq(status)].iloc[0]
                self.assertAlmostEqual(result.rmse, validation.rmse.mean())
                self.assertAlmostEqual(result.rmse_std, validation.rmse.std(ddof=0))
                fitted = joblib.load(artifacts / f"decision_tree_{status}_pipeline.joblib")
                self.assertEqual(list(fitted.named_steps), ["cleaner", "preprocessor", "model"])
                fields = raw.loc[[2, 3], PREDICTOR_COLUMNS].copy()
                fields.loc[2, "Agent"] = "NEW_AGENT"
                fields.loc[3, "Country"] = "NA"
                self.assertTrue(np.isfinite(fitted.predict(fields)).all())
                self.assertTrue(metadata["artifact_reload_checks"][status]["predictions_match"])

    def test_import_and_help_do_not_train_or_read_data(self):
        with (
            patch("pandas.read_csv", side_effect=AssertionError("Read on import/help")),
            patch("sklearn.model_selection.GridSearchCV.fit", side_effect=AssertionError("Fit on import/help")),
            patch("pathlib.Path.mkdir", side_effect=AssertionError("Write on import/help")),
            patch("joblib.dump", side_effect=AssertionError("Save on import/help")),
            redirect_stdout(io.StringIO()),
        ):
            importlib.reload(experiment)
            with patch("sys.argv", ["train_decision_tree.py", "--help"]):
                with self.assertRaises(SystemExit) as result:
                    experiment.main()
            self.assertEqual(result.exception.code, 0)


if __name__ == "__main__":
    unittest.main()
