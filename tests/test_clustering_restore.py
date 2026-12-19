"""End-to-end check that the clustering code still reproduces the published results.

This runs the same comparison as `python -m src.clustering.completion restore`:
refit the four frozen K-Means/GMM pipelines, save them to artifacts/clustering/completion/,
and require every label and GMM probability to match outputs/clustering/completion/assignments.csv.
It takes about 15 seconds. It fails if a code change alters any clustering result.
"""
import unittest

from src.clustering.completion import ASSIGNMENTS, descriptive
from src.preprocessing.clustering.population import RAW, ROOT


@unittest.skipUnless((ROOT / RAW).exists() and ASSIGNMENTS.exists(),
                     "Raw H2 data or published assignments are not available in this checkout")
class RestoreReproducesPublishedResults(unittest.TestCase):
    def test_all_published_assignments_are_reproduced(self):
        descriptive(restore=True)   # raises if any label or probability differs


if __name__ == "__main__":
    unittest.main()
