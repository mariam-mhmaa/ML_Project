"""Aligned clustering metrics, space-aware comparison, stability and uncertainty."""

import numpy as np
import pandas as pd
from sklearn import config_context
from sklearn.metrics import adjusted_rand_score, calinski_harabasz_score, davies_bouldin_score, silhouette_score

from src.preprocessing.clustering.population import digest_json


def prepared_frame(values, ids, columns=None):
    # Not used by the current pipeline (Attempt 1 leftover): wrap a matrix as a checked table.
    matrix = np.asarray(values, dtype=float)
    index = pd.Index(ids, name="booking_id")
    if matrix.ndim != 2 or matrix.shape[0] != len(index) or not np.isfinite(matrix).all():
        raise ValueError("Prepared features must be a finite, row-aligned matrix")
    if not index.is_unique or index.hasnans or matrix.shape[1] == 0 or matrix.shape[0] == 0:
        raise ValueError("Prepared features require unique IDs, rows and columns")
    return pd.DataFrame(matrix, index=index, columns=columns)


def _aligned(index, observations):
    # Safety check: labels must belong to the same bookings, in the same order.
    if not index.is_unique or index.hasnans or not index.equals(observations.index):
        raise ValueError("Use identical, ordered booking IDs")


def cluster_sizes(labels):
    # Count and share of bookings in each cluster.
    if len(labels) == 0 or labels.isna().any() or not labels.index.is_unique or labels.index.hasnans:
        raise ValueError("Cluster assignments require unique booking IDs and present labels")
    counts = labels.value_counts().sort_index()
    return [{"cluster": int(cluster), "count": int(count), "share": float(count / len(labels))}
            for cluster, count in counts.items()]


def _metric(value, name, index, population, space, reason=None):
    # Package one score with where it was measured (rows, view, booking-ID hash).
    score = None if value is None else float(value)
    if score is not None and not np.isfinite(score):
        raise ValueError(f"Nonfinite metric {name}")
    return {"metric": name, "value": score, "population": population, "space": space,
            "rows": len(index), "ids_sha256": digest_json(index.tolist()), "reason": reason}


def internal_metrics(matrix, labels, panel_ids, *, population, space, panel_distances=None):
    # Silhouette (3,000-booking panel), Davies-Bouldin and Calinski-Harabasz (all rows) for one labelling.
    _aligned(matrix.index, labels)
    cluster_sizes(labels)
    panel_index = pd.Index(panel_ids)
    if panel_index.empty or not panel_index.is_unique or not panel_index.isin(matrix.index).all():
        raise ValueError("Evaluation panel must be a unique subset of evaluation records")
    subset_labels = labels.loc[panel_index]
    records = []
    for metric, function in (("silhouette", silhouette_score),
                             ("davies_bouldin", davies_bouldin_score),
                             ("calinski_harabasz", calinski_harabasz_score)):
        sampled = metric == "silhouette"
        X, target = (matrix.loc[panel_index], subset_labels) if sampled else (matrix, labels)
        valid = 1 < target.nunique() < len(target)
        reason = None if valid else "requires at least two labels and fewer labels than rows"
        if sampled and valid and target.nunique() < labels.nunique():
            valid, reason = False, "panel omits an evaluation cluster"
        with config_context(working_memory=128):
            if valid and sampled and panel_distances is not None:
                if (not panel_distances.index.equals(X.index)
                        or not panel_distances.columns.equals(X.index)):
                    raise ValueError("Precomputed distances must use the exact ordered panel IDs")
                score = function(panel_distances, target, metric="precomputed")
            else:
                score = function(X, target) if valid else None
        records.append(_metric(score, metric, target.index, population, space, reason))
    coverage = [{"cluster": row["cluster"], "evaluation_count": row["count"],
                 "evaluation_share": row["share"], "panel_count": int(subset_labels.eq(row["cluster"]).sum())}
                for row in cluster_sizes(labels)]
    for row in coverage:
        row["below_one_percent"] = row["evaluation_share"] < .01
        row["panel_share"] = row["panel_count"] / len(subset_labels)
    return records, coverage


def model_metrics(model, algorithm, fit, evaluation, *, fit_population, evaluation_population, space):
    # Not used by the current pipeline (Attempt 1 leftover): inertia / AIC, BIC, log-likelihood.
    if algorithm == "kmeans":
        return [_metric(model.inertia_, "inertia", fit.index, fit_population, space)]
    if algorithm != "gmm":
        raise ValueError(f"Unsupported model metrics for {algorithm}")
    fit_scores, evaluation_scores = model.score_samples(fit.to_numpy()), model.score_samples(evaluation.to_numpy())
    result = [_metric(model.aic(fit.to_numpy()), "aic", fit.index, fit_population, space),
              _metric(model.bic(fit.to_numpy()), "bic", fit.index, fit_population, space)]
    for index, scores, name in ((fit.index, fit_scores, fit_population),
                                (evaluation.index, evaluation_scores, evaluation_population)):
        result += [_metric(np.sum(scores), "total_log_likelihood", index, name, space),
                   _metric(np.mean(scores), "mean_log_likelihood", index, name, space)]
    return result


def compare_values(first, second):
    """Only compare like metric definitions, ordered populations and fitted spaces."""
    # Not used by the current pipeline (Attempt 1 leftover).
    for key in ("metric", "population", "space", "rows", "ids_sha256"):
        if first[key] != second[key]:
            raise ValueError(f"Incompatible comparison: {key} differs")
    if first["value"] is None or second["value"] is None:
        raise ValueError("Cannot directly compare an undefined metric")
    return float(first["value"] - second["value"])


def partition_agreement(first, second):
    # Not used by the current pipeline (Attempt 1 leftover): ARI between two labellings.
    _aligned(first.index, second)
    cluster_sizes(first)
    cluster_sizes(second)
    return float(adjusted_rand_score(first, second))


def validate_probabilities(probabilities, labels=None):
    # Check GMM probabilities: each row between 0 and 1, summing to 1, matching the hard label.
    # Validate GMM membership probabilities and, if supplied, check that labels select the highest-probability component.
    values = probabilities.to_numpy(dtype=float)
    if (not len(probabilities) or probabilities.shape[1] < 2 or probabilities.columns.has_duplicates
            or not probabilities.index.is_unique or probabilities.index.hasnans
            or not np.isfinite(values).all() or (values < 0).any() or (values > 1).any()
            or not np.allclose(values.sum(axis=1), 1, rtol=0, atol=1e-8)):
        raise ValueError("Each GMM probability row must be finite, nonnegative and sum to one")
    if labels is not None:
        _aligned(probabilities.index, labels)
        if not np.array_equal(probabilities.columns.to_numpy()[values.argmax(axis=1)], labels.to_numpy()):
            raise ValueError("Hard labels disagree with maximum responsibility")


def membership_uncertainty(probabilities):
    # How sure the GMM is per booking: top probability, margin to 2nd, entropy.
    #margin=highest/second-highest, normalized-entropy---> 0=completely sure 1=completely unsure 50/50
    #This is the information a cutoff can't give
    validate_probabilities(probabilities)
    values = probabilities.to_numpy()
    p_log_p = np.zeros_like(values, dtype=float)
    positive = values > 0
    p_log_p[positive] = values[positive] * np.log(values[positive])
    largest = np.partition(values, -2, axis=1)[:, -2:]
    scores = pd.DataFrame({
        "max_probability": largest[:, 1],
        "margin": largest[:, 1] - largest[:, 0],
        "normalized_entropy": np.clip(-p_log_p.sum(axis=1) / np.log(values.shape[1]), 0, 1),
    }, index=probabilities.index)
    return scores, {"mean_max_probability": float(scores.max_probability.mean()),
                    "mean_normalized_entropy": float(scores.normalized_entropy.mean()),
                    "share_max_probability_below_0_8": float(scores.max_probability.lt(.8).mean()),
                    "effective_component_membership": {str(name): float(p.sum()) for name, p in probabilities.items()}}


def runtime_details(model, algorithm, fit_seconds, score_seconds):
    # Not used anywhere anymore (Attempt 1 leftover): fit time, iterations, convergence.
    details = {"fit_seconds": fit_seconds, "score_seconds": score_seconds, "iterations": int(model.n_iter_)}
    if algorithm == "gmm":
        details["converged"] = bool(model.converged_)
        details["lower_bound"] = float(model.lower_bound_)
    else:
        details.update(converged=None, reached_iteration_cap=bool(model.n_iter_ >= model.max_iter))
    return details


def distance_contributions(matrix, output_columns, pairs=10_000, seed=42):
    """Estimate typical contributions from reproducible random distinct-row pairs."""
    # Not used by the current pipeline (Attempt 1 leftover): which feature groups dominate distances.
    if len(matrix) < 2 or pairs < 1:
        raise ValueError("At least two rows and one sampled pair are required")
    if list(matrix.columns) != [column["name"] for column in output_columns]:
        raise ValueError("Distance column lineage does not match the reference matrix")
    rng = np.random.default_rng(seed)
    first = rng.integers(len(matrix), size=pairs)
    second = rng.integers(len(matrix) - 1, size=pairs)
    second += second >= first
    data = matrix.to_numpy()
    differences = (data[first] - data[second]) ** 2
    total = differences.sum(axis=1)
    grouped = {}
    for column in output_columns:
        grouped.setdefault(column["group"], []).append(column["position"])
    rows = []
    for group, positions in grouped.items():
        contribution = differences[:, positions].sum(axis=1)
        nonzero = contribution[contribution > 0]
        rows.append({"group": group, "pairs": pairs, "seed": seed, "mean_squared_distance": float(contribution.mean()),
                     "share_of_total_mean": float(contribution.mean() / total.mean()) if total.mean() else 0,
                     "p95_squared_distance": float(np.quantile(contribution, .95)),
                     "observed_max": float(contribution.max()), "nonzero_pair_share": float(len(nonzero) / pairs),
                     "conditional_mean_when_different": float(nonzero.mean()) if len(nonzero) else 0})
    return rows
