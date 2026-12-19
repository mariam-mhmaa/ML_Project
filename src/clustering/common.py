"""Shared model fitting, comparison, serialization and assignment helpers."""

from copy import deepcopy
import json
from tempfile import NamedTemporaryFile
from time import perf_counter
import warnings

import numpy as np
import pandas as pd
from scipy.optimize import linear_sum_assignment
from sklearn.cluster import KMeans
from sklearn.metrics import pairwise_distances
from sklearn.mixture import GaussianMixture

from src.clustering.evaluation import internal_metrics, membership_uncertainty
from src.preprocessing.clustering.feature_variants import no_history_reference, variants
from src.preprocessing.clustering.population import ROOT, Population, build_population, panel

CONFIG = ROOT / "src/clustering/configs/feature_definitions.json"
ESTIMATORS = {"kmeans": KMeans, "gmm": GaussianMixture}
POPULATION = ROOT / "data/preprocessed/clustering/final-reproduction"
SEED = 42
PANEL_SIZE = 3000
BASELINES = {"kmeans": "kmeans-mixed-4-lloyd-10", "gmm": "gmm-numeric-4-diag-0.001-2"}



def write_result(path, writer):
    """Write to a temporary file first and rename it, so a crash never leaves a half-written output."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(mode="w", suffix=".tmp", dir=path.parent, encoding="utf-8", newline="",
                            delete=False) as stage:
        temp = path.parent / stage.name
        try:
            writer(stage)
        except BaseException:
            stage.close()
            temp.unlink(missing_ok=True)
            raise
    temp.replace(path)


def write_json(path, data):
    write_result(path, lambda out: out.write(json.dumps(data, indent=2, ensure_ascii=False, allow_nan=False) + "\n"))


def write_csv(path, data, index=False):
    write_result(path, lambda out: data.to_csv(out, index=index, lineterminator="\n", float_format="%.12g"))


def representations():
    """Return the named feature representations (feature lists, transforms and weights) used in the search."""
    phase1 = json.loads(CONFIG.read_text(encoding="utf-8"))
    options = variants(phase1["baseline"])
    references = {"primary": phase1["reference"], "no_history": no_history_reference(phase1["reference"])}
    bounded = deepcopy(references["no_history"])
    bounded["name"] = "bounded"
    seasonal = deepcopy(bounded)
    seasonal["name"] = "seasonal"
    seasonal["features"].append({"name": "ArrivalMonth", "weight": .25, "normalize_cycle": True})
    for spec in seasonal["features"]:
        if spec["name"] in {"LeadTime", "MarketSegment", "CustomerType"}:
            spec["weight"] = .25
    reduced = dict(deepcopy(options["history_none"]), name="pca90", drop_constants=True,
                   pca={"n_components": .90})
    compact = next(run["preprocessing"] for run in phase1["smoke_runs"] if run["algorithm"] == "gmm")
    native = {name: options[name] for name in ("mixed", "history_none", "history_bounded", "lead_raw")}
    native.update(bounded=bounded, seasonal=seasonal, pca90=reduced, numeric=deepcopy(compact))
    return native, references


def configuration(algorithm, space, k, covariance="diag", reg=.01, starts=None, solver="lloyd", init=None):
    """Build one trial: a readable ID (e.g. kmeans-compact-4-lloyd-10) plus the sklearn parameters."""
    if algorithm == "kmeans":
        starts = 10 if starts is None else starts
        init = init or "k-means++"
        name = f"kmeans-{space}-{k}-{solver}-{starts}"
        if init != "k-means++":
            name += f"-{init}"
        params = dict(n_clusters=k, n_init=starts, init=init, algorithm=solver, max_iter=300, tol=1e-4)
    else:
        starts = 2 if starts is None else starts
        init = init or "kmeans"
        name = f"gmm-{space}-{k}-{covariance}-{reg:g}-{starts}"
        if init != "kmeans":
            name += f"-{init}"
        params = dict(n_components=k, covariance_type=covariance, reg_covar=reg, n_init=starts,
                      init_params=init, max_iter=200, tol=.001)
    return dict(id=name, algorithm=algorithm, representation=space, k=k,
                parameters=dict(params, random_state=SEED))


def open_population():
    """Open the saved fit/validation/test membership (built by population.py), or rebuild it."""
    original = POPULATION.parent / "h2-987be5f609f33094"
    try:
        return Population.open(ROOT, original)
    except (PermissionError, FileNotFoundError):
        return build_population(ROOT, POPULATION)


def scores(values, labels, ids, space, panel_ids, cached=None):
    """Silhouette (on the 3,000-booking panel), Davies-Bouldin and Calinski-Harabasz (on all rows)."""
    X = pd.DataFrame(values, index=ids)
    metrics, _ = internal_metrics(X, labels, panel_ids, population=space[0], space=space[1], panel_distances=cached)
    return {metric["metric"]: metric["value"] for metric in metrics}


class Comparison:
    """Score any set of labels in the same shared reference spaces, so different models are comparable.

    The reference preprocessors are fitted on fitting rows only. Each model is also scored in its own
    (native) space elsewhere, but only these shared spaces allow comparing different feature sets.
    """

    def __init__(self, raw, references, partition):
        self.raw = raw
        self.partition = partition
        self.panel, self.panel_metadata = panel(raw.index, PANEL_SIZE, SEED)
        self.references = references
        self.matrices, self.distances = {}, {}
        for name, transformer in references.items():
            matrix = pd.DataFrame(transformer.transform(raw), index=raw.index)
            self.matrices[name] = matrix
            dist = pairwise_distances(matrix.loc[self.panel])
            self.distances[name] = pd.DataFrame(dist, index=self.panel, columns=self.panel)

    def evaluate(self, labels):
        return {name: scores(matrix, labels, self.raw.index, (self.partition, name), self.panel, self.distances[name])
                for name, matrix in self.matrices.items()}


def fit_model(config, matrix):
    """Fit K-Means or GMM with the trial parameters; return the model, fit seconds and any warnings."""
    model = ESTIMATORS[config["algorithm"]](**config["parameters"])
    begin = perf_counter()
    with warnings.catch_warnings(record=True) as captured:
        warnings.simplefilter("always")
        model.fit(matrix)
    return model, perf_counter() - begin, [str(w.message) for w in captured]


def model_details(model, fit, evaluation):
    """Inertia for K-Means; BIC/AIC, log-likelihood and membership uncertainty for GMM."""
    details = {"iterations": int(model.n_iter_)}
    if hasattr(model, "inertia_"):
        return dict(details, inertia=float(model.inertia_), converged=bool(model.n_iter_ < model.max_iter))
    probability = pd.DataFrame(model.predict_proba(evaluation))
    _, uncertainty = membership_uncertainty(probability)
    return dict(details, converged=bool(model.converged_), bic=float(model.bic(fit)), aic=float(model.aic(fit)),
                fit_log_likelihood=float(model.score(fit)), evaluation_log_likelihood=float(model.score(evaluation)),
                mean_max_probability=uncertainty["mean_max_probability"],
                uncertain_share=uncertainty["share_max_probability_below_0_8"],
                mean_entropy=uncertainty["mean_normalized_entropy"], min_weight=float(model.weights_.min()))


def assign(pipeline, bookings):
    """Inference: predict clusters (and GMM probabilities) for new bookings with a saved pipeline."""
    labels = pipeline.predict(bookings)
    results = pd.DataFrame({"cluster": labels}, index=bookings.index)
    if hasattr(pipeline, "predict_proba"):
        probabilities = pd.DataFrame(pipeline.predict_proba(bookings), index=bookings.index)
        results["max_probability"] = probabilities.max(axis=1)
        results = results.join(probabilities.add_prefix("responsibility_"))
    return results


def align_labels(assignments, ids):
    if set(assignments) != {"booking_id", "cluster"}:
        raise ValueError("Expected exactly the columns booking_id and cluster")
    labels = assignments.set_index("booking_id")["cluster"]
    if not labels.index.is_unique or set(labels.index) != set(ids):
        raise ValueError("Assignments must cover the complete frozen validation cohort exactly once")
    if labels.isna().any() or not pd.api.types.is_integer_dtype(labels.dtype) or (labels < 0).any():
        raise ValueError("Cluster IDs must be nonnegative integers")
    return labels.loc[ids]


def group_subsample(fit, lineage, seed, fraction=.8):
    """Keep a random 80% of the duplicate groups (whole groups), for the stability check."""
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


def cross_partition_collisions(fit, validation):
    """Count validation rows whose model inputs exactly equal some fitting row (reduced-feature aliases)."""
    left = fit.drop_duplicates()
    matches = validation.merge(left, how="inner", on=list(fit.columns))
    return int(len(matches))


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))
