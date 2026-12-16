"""Run from the project root with python src/clustering/run_hierarchical.py."""
import hashlib
import json
import platform
import sys
from pathlib import Path
from importlib.metadata import version

import numpy as np
import pandas as pd
from sklearn.decomposition import PCA

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from src.clustering.hierarchical import BASELINE, evaluate, select_best
from src.preprocessing.clustering.preprocessing import (
    PROJECT_ROOT, TRAIN_INPUT, SOURCE_FEATURES, LEAKAGE_EXCLUSIONS, FOCUS_EXCLUSIONS,
    ClusteringFeatureBuilder, build_preprocessor, load_training_frame, RANDOM_STATE,
)

OUT = PROJECT_ROOT / "outputs/clustering/hierarchical"


def audit(columns):
    reasons = ["Advance planning", "Weekend part of stay", "Weekday part of stay",
               "Adult guests", "Child guests", "Infant guests", "Repeat visit indicator",
               "Prior cancellations", "Prior successful bookings", "Parking demand",
               "Requested services"]
    rows = [(c, "included", r) for c, r in zip(SOURCE_FEATURES, reasons, strict=True)]
    for decision, fields in [("leakage risk", LEAKAGE_EXCLUSIONS), ("outside scope", FOCUS_EXCLUSIONS)]:
        rows.extend((c, decision, r) for c, r in fields.items())
    if sorted(columns) != sorted(r[0] for r in rows):
        raise ValueError("Review H2 column decisions")
    return pd.DataFrame(rows, columns=["source_column", "decision", "reason"])


def main():
    OUT.mkdir(parents=True, exist_ok=True)

    def save(name, table):
        table.to_csv(OUT / (name + ".csv"), index=False)

    raw = load_training_frame()
    save("leakage_audit", audit(raw.columns))
    # Use the team's training-only imputation and scaling before sampling.
    population = ClusteringFeatureBuilder().fit_transform(raw[SOURCE_FEATURES])
    scaled = build_preprocessor().fit_transform(population)
    sample = population.sample(n=5000, random_state=RANDOM_STATE)
    x = scaled[sample.index]
    ids = pd.DataFrame({"shared_train_record_number": sample.index.to_numpy() + 1})
    save("sample_indices", ids)
    comparison = pd.DataFrame({"train_mean": population.mean(), "sample_mean": sample.mean(),
                               "train_median": population.median(), "sample_median": sample.median(),
                               "train_positive_share": (population > 0).mean(),
                               "sample_positive_share": (sample > 0).mean(),
                               "standardized_difference": (sample.mean()-population.mean())/population.std()})
    save("sampling_comparison", comparison.rename_axis("feature").reset_index())
    save("sampling_summary", pd.DataFrame([dict(training_rows=len(raw), sample_rows=len(x),
                                                 seed=RANDOM_STATE, replacement=False)]))
    scores, trees, labels = evaluate(x, RANDOM_STATE)
    scores["eligible"] = scores.min_share >= .01
    save("tuning_results", scores)
    best = select_best(scores)
    choices = {"baseline": BASELINE, "optimized": (best.linkage, best.metric, int(best.k))}
    # PCA only provides display coordinates. It cannot affect the selected cut.
    pca = PCA(n_components=2, svd_solver="full")
    coords = pca.fit_transform(x)
    ids[["PC1", "PC2"]] = coords
    metrics, profiles, sizes = [], [], []
    for name, key in choices.items():
        row = scores.set_index(["linkage", "metric", "k"]).loc[[key]].reset_index()
        row.insert(0, "configuration", name)
        save(name + "_metrics", row)
        metrics.append(row)
        ids[name] = y = labels[key]
        groups = sample.groupby(y)
        stats = groups.agg(["mean", "median"])
        stats.columns = ["_".join(c) for c in stats.columns]
        stats.insert(0, "configuration", name)
        profiles.append(stats.rename_axis("cluster").reset_index())
        counts = groups.size()
        sizes.append(pd.DataFrame(dict(configuration=name, cluster=counts.index,
                                       bookings=counts.values, share=counts.values/len(x))))
    results = pd.concat(metrics)
    save("model_comparison", results)
    save("cluster_assignments", ids)
    save("cluster_profiles", pd.concat(profiles))
    save("cluster_sizes", pd.concat(sizes))
    meta = dict(algorithm="Agglomerative hierarchical clustering", choices=choices,
                input_sha256=hashlib.sha256(TRAIN_INPUT.read_bytes()).hexdigest(),
                features=list(sample.columns), seed=RANDOM_STATE, test_data_used=False,
                python=platform.python_version(), versions={p: version(p) for p in
                ["scipy", "numpy", "pandas", "scikit-learn", "matplotlib"]},
                pca_variance_ratio=pca.explained_variance_ratio_.tolist(),
                selection="Minimum share >= 1%, then max Euclidean silhouette, max ARI, min DB, min k")
    (OUT / "experiment_metadata.json").write_text(json.dumps(meta, indent=2), encoding="utf8")
    print(results.to_string(index=False), flush=True)
    from src.clustering.hierarchical_visualizations import render
    render(OUT / "figures", sample, scores, choices, trees, ids, pca.explained_variance_ratio_)


if __name__ == "__main__":
    main()
