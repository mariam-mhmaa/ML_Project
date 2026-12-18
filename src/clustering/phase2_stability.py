"""Phase 2 seed and group-resampling stability on identical validation records."""

from itertools import combinations
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter
import json
import warnings

import numpy as np
import pandas as pd
from scipy.optimize import linear_sum_assignment
from sklearn.cluster import KMeans

from src.clustering.evaluation import cluster_sizes, partition_agreement
from src.clustering.experiments import _csv, _path, _write
from src.preprocessing.clustering.feature_contract import normalize_sources
from src.preprocessing.clustering.population import digest_json


def group_subsample(fit, lineage, seed, fraction=.8):
    groups = lineage.loc[fit.index, "group_id"]
    keys = groups.unique()
    chosen = np.random.default_rng(seed).choice(keys, size=round(len(keys) * fraction), replace=False)
    return fit.loc[groups.isin(chosen)]


def cluster_alignment(anchor, other):
    """Match clusters by maximum total Jaccard overlap, preserving unmatched groups."""
    if not anchor.index.equals(other.index):
        raise ValueError("Alignment requires identical ordered booking IDs")
    table = pd.crosstab(anchor, other)
    union = table.sum(axis=0).to_numpy()[None, :] + table.sum(axis=1).to_numpy()[:, None] - table.to_numpy()
    score = table.to_numpy() / union
    first, second = linear_sum_assignment(score, maximize=True)
    matched = dict(zip(first, second, strict=True))
    return [{"anchor": int(label), "other": int(table.columns[matched[i]]) if i in matched else None,
             "jaccard": float(score[i, matched[i]]) if i in matched else 0,
             "anchor_share": float(table.iloc[i, :].sum() / len(anchor)),
             "other_share": float(table.iloc[:, matched[i]].sum() / len(other)) if i in matched else 0}
            for i, label in enumerate(table.index)]


def stability(study, name, k, base_run):
    dest = study.output / "stability" / base_run["run_id"]
    dest.parent.mkdir(parents=True, exist_ok=True)
    completed = dest / "summary.json"
    if completed.exists():
        return json.loads(completed.read_text(encoding="utf-8"))
    base_path = Path(base_run["paths"]["validation_assignments"])
    base = pd.read_csv(base_path).set_index("booking_id")["cluster"]
    src = normalize_sources(study.validation, ("LeadTime", "RequiredCarParkingSpaces",
                            "PreviousCancellations", "PreviousBookingsNotCanceled", "TotalOfSpecialRequests",
                            "StaysInWeekNights", "StaysInWeekendNights"))
    panel_sizes = (("initialization", [17, 31, 73, 101]), ("group_subsample", [29, 53, 79, 113]))
    comparisons, details, per_cluster = [], [], []
    for mode, seeds in panel_sizes:
        predictions = [("original", base)]
        for seed in seeds:
            raw = study.fit if mode == "initialization" else group_subsample(study.fit, study.lineage, seed)
            estimator_seed = seed if mode == "initialization" else 42
            params = {**study.config["kmeans"], "n_clusters": k, "random_state": estimator_seed}
            settings = {"phase": 2, "algorithm": "kmeans", "purpose": "stability_" + mode, "population_version": study.config["population"],
                        "representation": name, "preprocessing": study.configs[name], "hyperparameters": params,
                        "fit_rows": len(raw), "validation_rows": len(study.validation), "sampling_seed": seed,
                        "fit_ids_sha256": digest_json(raw.index.tolist()), "panel": {"rows": len(study.validation),
                        "ordered_ids_sha256": digest_json(study.validation.index.tolist())},
                        "tier": "stability", "base_run_id": base_run["run_id"], "provenance": study.versions,
                        "hypothesis": "Measure agreement on fixed validation records under seed or fit-group perturbations."}
            run_id = study.registry.start(settings)
            try:
                with warnings.catch_warnings(record=True) as captured:
                    warnings.simplefilter("always")
                    item, hit = study.prepare(study.configs[name], raw)
                    before = perf_counter()
                    model = KMeans(**params).fit(item.fit.to_numpy())
                    elapsed = perf_counter() - before
                    labels = pd.Series(model.predict(item.validation.to_numpy()), index=base.index, name="cluster")
                sizes = cluster_sizes(labels)
                record = {"mode": mode, "seed": seed, "run_id": run_id, "fit_rows": len(raw), "fit_seconds": elapsed,
                          "cache_hit": hit, "iterations": int(model.n_iter_), "iteration_cap": bool(model.n_iter_ >= model.max_iter),
                          "cluster_sizes": sizes, "ari_to_base": partition_agreement(base, labels),
                          "minimum_share": min(row["share"] for row in sizes), "maximum_share": max(row["share"] for row in sizes),
                          "assigned_clusters": len(sizes), "warnings": item.warnings + [str(w.message) for w in captured]}
                study.registry.transition(run_id, "completed", record)
            except BaseException as error:
                study.registry.transition(run_id, "failed" if isinstance(error, Exception) else "interrupted", {"error": str(error)})
                raise
            predictions.append((str(seed), labels))
            details.append(record)
            for match in cluster_alignment(base, labels):
                anchor = src.loc[base.eq(match["anchor"])]
                other = src.loc[labels.eq(match["other"])]
                delta = (other.mean() - anchor.mean()).dropna().to_dict()
                per_cluster.append({"mode": mode, "seed": seed, **match,
                                    **{f"mean_delta_{name}": float(value) for name, value in delta.items()}})
        for (a, left), (b, right) in combinations(predictions, 2):
            comparisons.append({"mode": mode, "first": a, "second": b, "ari": partition_agreement(left, right)})
    summary = {"representation": name, "k": k, "baseline_run_id": base_run["run_id"], "path": _path(dest), "trials": details,
               "ari": pd.DataFrame(comparisons).groupby("mode")["ari"].agg(["mean", "std", "min", "max"]).to_dict("index"),
               "cluster_jaccard": pd.DataFrame(per_cluster).groupby(["mode", "anchor"])["jaccard"].agg(
                   ["mean", "min", "max"]).reset_index().to_dict("records")}
    with TemporaryDirectory(prefix=".stability-", dir=dest.parent) as staging:
        publish = Path(staging) / dest.name
        publish.mkdir()
        _csv(publish / "pairwise_ari.csv", pd.DataFrame(comparisons))
        _csv(publish / "cluster_alignment.csv", pd.DataFrame(per_cluster))
        _write(publish / "summary.json", summary)
        publish.rename(dest)
    return summary
