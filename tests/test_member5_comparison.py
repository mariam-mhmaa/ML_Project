import json
import unittest
import pandas as pd
from src.clustering.completion import OUTPUT

HERE = OUTPUT.parent / "member5"


class ComparisonTests(unittest.TestCase):
    # --- Check that all three methods use the same scoring samples ---
    def test_common_panels(self):
        #We check the scoring samples agree with the ones used for K-Means and GMM
        panels = json.loads((HERE/"panels.json").read_text())
        self.assertEqual(panels["complete"],json.loads((OUTPUT/"projection.json").read_text())["common_panel"])
        self.assertIn(panels["validation"]["ordered_ids_sha256"], (OUTPUT/"freeze.json").read_text())
        data = pd.read_csv(HERE/"comparison.csv")
        #We expect 3 algorithms x 2 versions x 2 sets of bookings x 3 feature views
        self.assertEqual(len(data),36)
        for (_, _), block in data.groupby(["scope","space"]):
            #Each comparison should include all 6 versions scored on the same number of rows
            self.assertEqual(block.model.nunique(),6)
            self.assertEqual(block.rows.nunique(),1)
            self.assertFalse(block.isna().any().any())
        #We check that combining the tables kept Member 4's scores
        original = pd.read_csv(OUTPUT/"comparison.csv")
        pd.testing.assert_frame_equal(original, data.iloc[:len(original)][original.columns])

    # --- Match the cluster labels to booking IDs ---
    def test_assignments(self):
        #We use booking IDs to check that the assignments cover the same reservations
        ids = pd.read_csv(OUTPUT/"assignments.csv",usecols=["booking_id"]).booking_id
        for role in ("baseline","optimized"):
            full = pd.read_csv(HERE/f"{role}_complete_descriptive_in_sample.csv",index_col=0)
            val = pd.read_csv(HERE/f"{role}_reused_validation.csv",index_col=0)
            self.assertEqual(list(full.index),list(ids))
            self.assertEqual(val.index.nunique(),9499)
            pd.testing.assert_frame_equal(val,full.loc[val.index])
