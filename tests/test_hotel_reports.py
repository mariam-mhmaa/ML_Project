"""The offline GUI must match the saved validation and reserved-test rows."""
import csv
import json
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


class ReportTests(unittest.TestCase):
    # --- Check the GUI results against the original tables ---
    def test_supervised_snapshot(self):
        script = (ROOT / "gui/reports.js").read_text(encoding="utf8")
        #We read the results the GUI actually displays
        study = json.loads(script.split(" = ", 1)[1].strip().removesuffix(";"))["study"]
        for task in ("classification", "regression"):
            folder = ROOT / "outputs/evaluation/supervised" / task
            with (folder / "test_results.csv").open(encoding="utf-8-sig") as source:
                #We look up each model by name to compare it with the team's test results
                results = {r["model_name"]: r for r in csv.DictReader(source)}
            with (ROOT / "outputs/supervised_comparison" / task / "all_metrics.csv").open(
                encoding="utf-8-sig"
            ) as source:
                validation = {r["configuration"]: r for r in csv.DictReader(source)}
            self.assertCountEqual([r["configuration"] for r in study[task]], list(results))
            #We expect one selected model for each task
            self.assertEqual(sum(r["selected"] for r in study[task]), 1)
            for row in study[task]:
                name = row["configuration"]
                #We check test scores separately from the validation scores used to choose the model
                self.assertEqual(row["test"], results[name])
                self.assertEqual(row["selected"], results[name]["selected_by_validation"] == "True")
                self.assertTrue(validation[name].items() <= row.items())
            # --- Check the displayed figures against the originals ---
            for figure in (folder / "figures").glob("*.svg"):
                published = ROOT / "gui/plots" / (task + "_" + figure.name)
                #We check the GUI copy of each graph matches the original file
                self.assertEqual(figure.read_text(encoding="utf8"), published.read_text(encoding="utf8"))
