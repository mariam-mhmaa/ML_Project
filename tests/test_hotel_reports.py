"""The offline GUI must match the saved validation and reserved-test rows."""
import csv
import json
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


class ReportTests(unittest.TestCase):
    def test_supervised_snapshot(self):
        script = (ROOT / "gui/reports.js").read_text(encoding="utf8")
        study = json.loads(script.split(" = ", 1)[1].strip().removesuffix(";"))["study"]
        for task in ("classification", "regression"):
            folder = ROOT / "outputs/evaluation/supervised" / task
            with (folder / "test_results.csv").open(encoding="utf-8-sig") as source:
                results = {r["model_name"]: r for r in csv.DictReader(source)}
            with (ROOT / "outputs/supervised_comparison" / task / "all_metrics.csv").open(
                encoding="utf-8-sig"
            ) as source:
                validation = {r["configuration"]: r for r in csv.DictReader(source)}
            self.assertCountEqual([r["configuration"] for r in study[task]], list(results))
            self.assertEqual(sum(r["selected"] for r in study[task]), 1)
            for row in study[task]:
                name = row["configuration"]
                self.assertEqual(row["test"], results[name])
                self.assertEqual(row["selected"], results[name]["selected_by_validation"] == "True")
                self.assertTrue(validation[name].items() <= row.items())
            for figure in (folder / "figures").glob("*.svg"):
                published = ROOT / "gui/plots" / (task + "_" + figure.name)
                self.assertEqual(figure.read_text(encoding="utf8"), published.read_text(encoding="utf8"))
