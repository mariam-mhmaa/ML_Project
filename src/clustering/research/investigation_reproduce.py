"""Reproduce the single weight interaction and the recorded small shortlist.

Run after focused_investigation screen and extend. This is an explicit recipe,
not an automatic selection or replacement of the approved models.
"""
from copy import deepcopy

from threadpoolctl import threadpool_limits

from src.clustering.research.focused_investigation import Investigation, trial_configuration


SHORTLIST = [
    "kmeans-compact-4-lloyd-10",
    "kmeans-compact-4-lloyd-20",
    "kmeans-compact-3-lloyd-1",
    "kmeans-compact-2-lloyd-10",
    "kmeans-compact-4-lloyd-20-TotalOfSpecialRequests-1",
    "gmm-timing-2-diag-0.005-3",
    "gmm-timing-2-tied-0.01-3",
    "gmm-timing-2-full-0.0001-3",
    "gmm-timing-8-diag-0.0001-3",
]


def main():
    with threadpool_limits(limits=2):
        study = Investigation()
        config = trial_configuration("kmeans", 4, starts=20)
        spec = deepcopy(study.protocol["representations"]["compact"])
        for feature in spec["features"]:
            if feature["name"] == "TotalOfSpecialRequests":
                feature["weight"] = 1.
        study.evaluate(config, "weight_estimator_interaction", spec=spec,
                       suffix="-TotalOfSpecialRequests-1")
        study.coverage()
        study.stability(SHORTLIST)


if __name__ == "__main__":
    main()
