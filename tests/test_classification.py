"""Classification preparation and predictor-only inference behavior."""

import pickle
import unittest

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.pipeline import Pipeline

from src.preprocessing.classification.preprocessing import (
    EXPECTED_INPUT_COLUMNS, NUMERIC_COLUMNS, OHE_CATEGORICAL_COLUMNS, PREDICTOR_COLUMNS,
    TARGET_COLUMN, apply_missing_rules, build_modeling_pipeline,
    build_preprocessor, clean_predictors, collect_unexpected_missing_markers,
    prepare_training_frame, strip_text_whitespace,
)


def sample_frame():
    rows = []
    for i in range(16):
        row = {column: "0" for column in EXPECTED_INPUT_COLUMNS}
        row.update({column: "A" for column in OHE_CATEGORICAL_COLUMNS})
        row.update({
            "LeadTime": str(i * 10), "ArrivalDateYear": "2016",
            "ArrivalDateMonth": "January", "ArrivalDateWeekNumber": "2",
            "ArrivalDateDayOfMonth": "10", "StaysInWeekNights": "2",
            "Adults": "2", "Children": "NA" if i == 0 else "0",
            "Country": "NULL" if i == 0 else "PRT",
            "Agent": "       NULL" if i % 2 else " 9 ",
            "Company": "       NULL", "IsCanceled": str(i % 2),
        })
        rows.append(row)
    return pd.DataFrame(rows, columns=EXPECTED_INPUT_COLUMNS)


class ClassificationContractTests(unittest.TestCase):
    def test_predictor_only_inputs_and_true_missing_values(self):
        frame = sample_frame()[PREDICTOR_COLUMNS].copy()
        frame.loc[0, ["Children", "Country", "Agent"]] = None
        cleaned = clean_predictors(frame)
        self.assertNotIn(TARGET_COLUMN, cleaned)
        self.assertTrue(pd.isna(cleaned.loc[0, "Children"]))
        self.assertEqual(cleaned.loc[0, "Country"], "Unknown")
        self.assertEqual(cleaned.loc[0, "Agent"], "NotApplicable")

    def test_namibia_code_is_not_flagged_as_missing(self):
        frame = sample_frame()[PREDICTOR_COLUMNS].copy()
        frame.loc[0, "Country"] = "NA"
        cleaned = clean_predictors(frame)
        self.assertEqual(cleaned.loc[0, "Country"], "NA")
        self.assertTrue(collect_unexpected_missing_markers(cleaned).empty)

    def test_pipeline_matches_legacy_prepared_input_model(self):
        raw = sample_frame()
        before = raw.copy(deep=True)
        prepared = prepare_training_frame(raw)
        y = prepared[TARGET_COLUMN]
        # The old experiment filled missing Children with fixed zero in its CSV.
        legacy = prepared.copy()
        legacy["Children"] = legacy["Children"].fillna(0)
        old = Pipeline([
            ("preprocessor", build_preprocessor()),
            ("model", RandomForestClassifier(n_estimators=5, max_depth=3, random_state=42)),
        ]).fit(legacy[PREDICTOR_COLUMNS], y)
        new = build_modeling_pipeline(
            RandomForestClassifier(n_estimators=5, max_depth=3, random_state=42)
        ).fit(raw[PREDICTOR_COLUMNS], y)
        np.testing.assert_array_equal(new.predict(raw), old.predict(legacy))
        np.testing.assert_allclose(new.predict_proba(raw), old.predict_proba(legacy))
        reloaded = pickle.loads(pickle.dumps(new))
        np.testing.assert_allclose(reloaded.predict_proba(raw), new.predict_proba(raw))
        pd.testing.assert_frame_equal(raw, before)

    def test_missing_duplicate_columns_and_invalid_target(self):
        raw = sample_frame()
        with self.assertRaises(ValueError):
            clean_predictors(raw.drop(columns="Country"))
        with self.assertRaises(ValueError):
            clean_predictors(pd.concat([raw, raw[["LeadTime"]]], axis=1))
        raw.loc[0, TARGET_COLUMN] = "2"
        with self.assertRaises(ValueError):
            prepare_training_frame(raw)

    def test_training_labels_are_preserved_and_children_stay_missing_until_fit(self):
        raw = sample_frame()
        stripped, _ = strip_text_whitespace(raw)
        legacy, _ = apply_missing_rules(stripped)
        fresh = prepare_training_frame(raw)
        self.assertEqual(fresh[TARGET_COLUMN].astype(str).tolist(), raw[TARGET_COLUMN].tolist())
        self.assertEqual(fresh["Country"].tolist(), legacy["Country"].tolist())
        np.testing.assert_allclose(fresh["Children"], pd.to_numeric(legacy["Children"]), equal_nan=True)
        self.assertTrue(pd.isna(fresh.loc[0, "Children"]))

    def test_child_median_is_learned_from_training_not_new_inputs(self):
        raw = sample_frame()
        raw["Children"] = "2"
        raw.loc[0, "Children"] = "NA"
        pipeline = build_modeling_pipeline(RandomForestClassifier(n_estimators=2, random_state=42))
        pipeline.fit(raw[PREDICTOR_COLUMNS], raw[TARGET_COLUMN].astype(int))
        numeric = pipeline.named_steps["preprocessor"].named_transformers_["numeric"]
        numeric_columns = [column for column in NUMERIC_COLUMNS if column != "IsRepeatedGuest"] + ["IsRepeatedGuest"]
        self.assertEqual(numeric.named_steps["imputer"].statistics_[numeric_columns.index("Children")], 2.0)
        unknown = raw.iloc[[0]].copy()
        before = numeric.named_steps["imputer"].statistics_.copy()
        pipeline.predict(unknown)
        np.testing.assert_array_equal(numeric.named_steps["imputer"].statistics_, before)


if __name__ == "__main__":
    unittest.main()
