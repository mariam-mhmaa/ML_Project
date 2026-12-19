import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import pandas as pd
from sklearn.decomposition import PCA

from src.clustering.completion import projected_geometry
from src.clustering.completion_study import candidates
from src.clustering.common import representations
from src.preprocessing.clustering.completion.cohort import read_descriptive_bookings
from src.preprocessing.clustering.completion.features import completion_features, completion_references
from src.preprocessing.clustering.feature_contract import BLOCKED
from src.preprocessing.clustering.population import RAW, SOURCES, fingerprint


class CompletionContractTests(unittest.TestCase):
    def test_raw_cohort_excludes_no_party_without_using_blocked_values(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            source = root / RAW
            source.parent.mkdir(parents=True)
            frame = pd.DataFrame({field: ["1", "0", "0"] for field in SOURCES})
            frame["Children"] = ["NULL", "0", "1"]
            frame["ADR"] = ["40000", "0", "broken"]
            frame["IsCanceled"] = ["0", "1", "0"]
            frame.to_csv(source, index=False)
            cohort, excluded = read_descriptive_bookings(root, fingerprint(source))
            self.assertEqual(excluded.raw_record_number.tolist(), [2])
            self.assertEqual(cohort.index.str[-6:].tolist(), ["000001", "000003"])
            self.assertFalse(set(cohort).intersection(BLOCKED))

    def test_raw_cohort_rejects_wrong_snapshot_before_pandas_read(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            source = root / RAW
            source.parent.mkdir(parents=True)
            source.write_bytes(b"unchanged")
            with patch("src.preprocessing.clustering.completion.cohort.pd.read_csv") as read:
                with self.assertRaisesRegex(ValueError, "snapshot"):
                    read_descriptive_bookings(root, "wrong")
                read.assert_not_called()

    def test_projected_diagonal_covariance_uses_fitted_pca_rotation(self):
        fit = np.array([[0., 0., 1.], [1., 3., 7.], [-1., -4., 0.], [1., 0., 1.]])
        pca = PCA(n_components=2).fit(fit)
        model = SimpleNamespace(covariance_type="diag", n_components=2,
                                means_=fit[:2], covariances_=np.array([[1., 3., 2.], [5., 1., 4.]]))
        actual = projected_geometry(model, pca)
        np.testing.assert_allclose(actual["centers"], pca.transform(fit[:2]))
        np.testing.assert_allclose(actual["covariances"][0], pca.components_ @ np.diag([1., 3., 2.]) @ pca.components_.T)

    def test_declared_shared_geometries_differ_from_every_candidate(self):
        features = completion_features(representations()[0])
        for reference in completion_references().values():
            for trial in candidates():
                native = features[trial["representation"]]
                self.assertNotEqual(reference["features"], native["features"])


class FreezeCheckTests(unittest.TestCase):
    """Data and model-defining files are enforced; Python source hashes are not."""

    def check_with(self, changed_suffix):
        from src.clustering import completion
        real = completion.fingerprint
        fake = lambda path: "0" * 64 if str(path).replace("\\", "/").endswith(changed_suffix) else real(path)
        with patch.object(completion, "fingerprint", fake):
            return completion.verify_freeze()

    def test_editing_source_code_is_allowed(self):
        self.assertIn("models", self.check_with("src/clustering/common.py"))

    def test_changed_data_is_rejected(self):
        with self.assertRaisesRegex(ValueError, "Frozen input changed"):
            self.check_with("data/raw/H2.csv")

    def test_changed_model_selection_is_rejected(self):
        with self.assertRaisesRegex(ValueError, "Frozen input changed"):
            self.check_with("src/clustering/configs/completion_selection.json")


if __name__ == "__main__":
    unittest.main()
