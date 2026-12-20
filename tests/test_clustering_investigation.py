"""Scientific contracts for the separate, non-publishing investigation."""
from copy import deepcopy
import json
from pathlib import Path
from types import SimpleNamespace
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
import pandas as pd

from src.clustering.common import Comparison, fit_model, scores
from src.clustering.research.focused_investigation import Investigation, OUTPUT, trial_configuration
from src.clustering.research.investigation_navigation import add_supplementary_navigation
from src.clustering.research.investigation_review import controlled_comparisons
from src.clustering.research import investigation_outcomes
from src.clustering.research import focused_investigation
from src.preprocessing.clustering.transformers import BookingPreprocessor
from test_clustering_preprocessing import bookings


class InvestigationContractTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.trials = json.loads((OUTPUT / "trials.json").read_text(encoding="utf-8"))

    def test_same_feature_controls_keep_original_estimator_settings(self):
        for algorithm in ["kmeans", "gmm"]:
            original = next(row for row in self.trials.values() if row["algorithm"] == algorithm and "A_original_baseline" in row["stages"])
            same_features = self.trials[algorithm + "-same-feature-baseline"]
            self.assertEqual(original["parameters"], same_features["parameters"])
            self.assertNotEqual(original["preprocessing"], same_features["preprocessing"])
        comparison = controlled_comparisons(self.trials)
        self.assertEqual(len(comparison), 24)
        self.assertEqual(set(comparison.space), {"native", "behaviour_reference", "mixed_reference"})

    def test_search_obeys_fixed_solver_and_gmm_initialization(self):
        for row in self.trials.values():
            parameters = row["parameters"]
            if row["algorithm"] == "kmeans":
                self.assertEqual(parameters["algorithm"], "lloyd")
            elif any(stage in row["stages"] for stage in ["gmm_count_covariance", "gmm_regularization"]):
                self.assertEqual(parameters["n_init"], 3)
                self.assertEqual(parameters["init_params"], "kmeans")
        self.assertEqual(trial_configuration("gmm", 2)["parameters"]["n_init"], 3)

    def test_each_initial_weight_control_changes_exactly_one_weight(self):
        approved = self.trials["kmeans-compact-4-lloyd-10"]
        controls = [row for row in self.trials.values() if "weight_one_factor" in row["stages"]]
        self.assertEqual(len(controls), 4)
        for row in controls:
            self.assertEqual(row["parameters"], approved["parameters"])
            changes = [(a, b) for a, b in zip(approved["preprocessing"]["features"], row["preprocessing"]["features"]) if a != b]
            self.assertEqual(len(changes), 1)
            before, after = changes[0]
            self.assertIn(after["name"], ["TotalOfSpecialRequests", "WeekendRatio"])
            after = dict(after)
            after["weight"] = before["weight"]
            self.assertEqual(before, after)

    def test_one_component_density_reference_has_no_clustering_scores(self):
        frame = pd.DataFrame(np.arange(12).reshape(6, 2))
        labels = pd.Series(np.zeros(6, dtype=int), index=frame.index)
        result = scores(frame, labels, frame.index, ("validation", "timing"), list(frame.index))
        self.assertTrue(all(value is None for value in result.values()))
        for row in self.trials.values():
            if row["algorithm"] == "gmm" and row["k"] == 1:
                self.assertTrue(all(value is None for space in row["metrics"].values() for value in space.values()))
                self.assertTrue(np.isfinite(row["bic"]))

    def test_cached_identifier_cannot_silently_reuse_different_settings(self):
        study = Investigation.__new__(Investigation)
        trial = deepcopy(self.trials["kmeans-compact-4-lloyd-10"])
        study.protocol = {"representations": {"compact": trial["preprocessing"]}}
        study.trials = {trial["id"]: trial}
        config = deepcopy(trial["config"])
        config["parameters"]["tol"] = .1
        with self.assertRaisesRegex(ValueError, "Cached trial settings differ"):
            study.evaluate(config, "test")

    def test_outcomes_cannot_be_read_before_candidate_review(self):
        with tempfile.TemporaryDirectory() as folder:
            with patch.object(investigation_outcomes, "OUTPUT", Path(folder)):
                with patch.object(investigation_outcomes.pd, "read_csv") as read:
                    with self.assertRaisesRegex(FileNotFoundError, "outcome-blind"):
                        investigation_outcomes.main()
                    read.assert_not_called()

    def test_dashboard_extension_preserves_scripts_and_is_idempotent(self):
        html = '<header><nav>Explorer</nav></header><script id="payload">{"x":[1,2]}</script><script>update(true);</script>'
        updated = add_supplementary_navigation(html)
        self.assertTrue(updated.endswith(html[html.index("<script"):]))
        self.assertEqual(add_supplementary_navigation(updated), updated)
        self.assertEqual(updated.count('id="supplementary-review"'), 1)

    def test_each_shortlisted_candidate_has_both_perturbation_types(self):
        stability = pd.read_csv(OUTPUT / "stability.csv")
        self.assertEqual(stability.id.nunique(), 9)
        for _, rows in stability.groupby("id"):
            self.assertEqual(len(rows), 6)
            self.assertEqual(set(rows.kind), {"seed", "sample"})
            self.assertEqual(set(rows.seed), {17, 31, 73})

    def test_small_stability_run_preserves_anchor_and_refits_group_subsets(self):
        study = Investigation.__new__(Investigation)
        data = bookings(36)
        study.fitting, study.validation = data.iloc[:24], data.iloc[24:]
        study.population = SimpleNamespace(membership=pd.DataFrame({
            "booking_id": study.fitting.index, "group_id": range(24)}))
        spec = self.trials["kmeans-compact-4-lloyd-10"]["preprocessing"]
        reference = BookingPreprocessor(spec).fit(study.fitting)
        study.comparison = Comparison(study.validation, {"behaviour_reference": reference}, "test")
        study.prepared = {}
        study.native_distance_key = None
        study.executions = []
        _, fitting_values, validation_values = study.prepare(spec)
        config = trial_configuration("kmeans", 2, starts=1)
        config["id"] += "-synthetic-test"
        model, _, _ = fit_model(config, fitting_values)
        labels = pd.Series(model.predict(validation_values), index=study.validation.index)
        identifier = config["id"]
        study.trials = {identifier: dict(id=identifier, config=config, preprocessing=spec,
            metrics=study.comparison.evaluate(labels), stages=["synthetic_test"])}
        before = fitting_values.copy()
        with tempfile.TemporaryDirectory() as folder:
            with patch.object(focused_investigation, "OUTPUT", Path(folder)):
                with patch.object(study, "save"):
                    study.stability([identifier])
            results = pd.read_csv(Path(folder) / "stability.csv")
            self.assertEqual(len(results), 6)
        self.assertEqual(len(study.executions), 7)
        seed_rows = [row["fit_rows"] for row in study.executions if row["stage"] == "stability_seed"]
        sample_rows = [row["fit_rows"] for row in study.executions if row["stage"] == "stability_sample"]
        self.assertEqual(seed_rows, [24, 24, 24])
        self.assertEqual(sample_rows, [19, 19, 19])
        np.testing.assert_array_equal(fitting_values, before)


if __name__ == "__main__":
    unittest.main()
