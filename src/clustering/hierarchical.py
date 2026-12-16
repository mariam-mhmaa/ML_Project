"""Fit seven merge trees and compare their cuts in a common feature space."""
from time import perf_counter

import numpy as np
import pandas as pd
from scipy.cluster.hierarchy import linkage, cut_tree
from scipy.spatial.distance import pdist, squareform
from sklearn.metrics import (adjusted_rand_score, calinski_harabasz_score,
                             davies_bouldin_score, silhouette_score)

COUNTS = tuple(range(2, 11))
BASELINE = ("ward", "euclidean", 4)
METHODS = [(m, d) for m in ("ward", "average", "complete", "single")
           for d in ("euclidean", "manhattan") if m != "ward" or d == "euclidean"]


def build_tree(x, method, metric):
    # SciPy calls Manhattan distance cityblock. Ward needs Euclidean geometry.
    return linkage(x, method=method, metric="cityblock" if metric == "manhattan" else metric)


def evaluate(x, seed=42):
    # Evaluate every candidate using identical Euclidean distances, including
    # candidates built with Manhattan linkage. Reuse the matrix for all 63 cuts.
    distances = squareform(pdist(x))
    rng = np.random.default_rng(seed)
    subsets = [np.sort(rng.choice(len(x), int(.8 * len(x)), replace=False))
               for _ in range(3)]
    rows, trees, labels = [], {}, {}
    for method, metric in METHODS:
        start = perf_counter()
        tree = build_tree(x, method, metric)
        seconds = perf_counter() - start
        trees[method, metric] = tree
        cuts = cut_tree(tree, n_clusters=COUNTS)
        # Rebuild on three smaller samples, holding fitted scaling fixed.
        # ARI compares the same bookings even when cluster IDs are permuted.
        repeats = [cut_tree(build_tree(x[idx], method, metric), n_clusters=COUNTS)
                   for idx in subsets]
        for j, k in enumerate(COUNTS):
            y = cuts[:, j]
            labels[method, metric, k] = y
            sizes = np.bincount(y)
            if len(sizes) != k or not sizes.min():
                raise ValueError("Unexpected cut size")
            stability = [adjusted_rand_score(y[idx], rep[:, j])
                         for idx, rep in zip(subsets, repeats)]
            rows.append(dict(linkage=method, metric=metric, k=k,
                             silhouette=silhouette_score(distances, y, metric="precomputed"),
                             davies_bouldin=davies_bouldin_score(x, y),
                             calinski_harabasz=calinski_harabasz_score(x, y),
                             min_share=sizes.min()/len(x), stability_ari=np.mean(stability),
                             tree_fit_seconds=seconds))
    return pd.DataFrame(rows), trees, labels


def select_best(scores):
    # Avoid winning by isolating rare outliers. Rank eligible partitions
    # by separation, breaking ties by stability, compactness and simplicity.
    valid = scores[scores.min_share >= .01]
    if valid.empty:
        raise ValueError("No cut meets the 1% minimum segment size")
    return valid.sort_values(["silhouette", "stability_ari", "davies_bouldin", "k"],
                             ascending=[False, False, True, True]).iloc[0]
