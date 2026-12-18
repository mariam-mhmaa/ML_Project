import json
import unittest
import pandas as pd
from src.clustering.completion import OUTPUT

HERE = OUTPUT.parent / "member5"


class ComparisonTests(unittest.TestCase):
    def test_common_panels(self):
        panels = json.loads((HERE/"panels.json").read_text())
        self.assertEqual(panels["complete"],json.loads((OUTPUT/"projection.json").read_text())["common_panel"])
        self.assertIn(panels["validation"]["ordered_ids_sha256"], (OUTPUT/"freeze.json").read_text())
        data = pd.read_csv(HERE/"comparison.csv")
        self.assertEqual(len(data),36)
        for (_, _), block in data.groupby(["scope","space"]):
            self.assertEqual(block.model.nunique(),6)
            self.assertEqual(block.rows.nunique(),1)
            self.assertFalse(block.isna().any().any())
        original = pd.read_csv(OUTPUT/"comparison.csv")
        pd.testing.assert_frame_equal(original, data.iloc[:len(original)][original.columns])

    def test_assignments(self):
        ids = pd.read_csv(OUTPUT/"assignments.csv",usecols=["booking_id"]).booking_id
        for role in ("baseline","optimized"):
            full = pd.read_csv(HERE/f"{role}_complete_descriptive_in_sample.csv",index_col=0)
            val = pd.read_csv(HERE/f"{role}_reused_validation.csv",index_col=0)
            self.assertEqual(list(full.index),list(ids))
            self.assertEqual(val.index.nunique(),9499)
            pd.testing.assert_frame_equal(val,full.loc[val.index])
