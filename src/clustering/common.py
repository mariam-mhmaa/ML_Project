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

CONFIG = ROOT / "src/clustering/configs/feature_definitions.json"  # Saved feature definitions for the experiments.
ESTIMATORS = {"kmeans": KMeans, "gmm": GaussianMixture}  # Map each algorithm name to its sklearn class.
POPULATION = ROOT / "data/preprocessed/clustering/final-reproduction"  # Fallback location for rebuilding split membership.
SEED = 42  # Make random initialization and evaluation sampling reproducible.
PANEL_SIZE = 3000  # Maximum sample size used for Silhouette; DBI and CH use all evaluation rows.
BASELINES = {"kmeans": "kmeans-mixed-4-lloyd-10", "gmm": "gmm-numeric-4-diag-0.001-2"}
# These identify the original baseline trials, not the selected final configurations.



def write_result(path, writer):
    """Write to a temporary file first and rename it, so a crash never leaves a half-written output."""
    path.parent.mkdir(parents=True, exist_ok=True)
    # Keep the temporary file beside the destination so replacement stays on the same filesystem.
    with NamedTemporaryFile(mode="w", suffix=".tmp", dir=path.parent, encoding="utf-8", newline="",
                            delete=False) as stage:
        temp = path.parent / stage.name
        try:
            writer(stage)  # The caller supplies how to write the content, such as JSON or CSV.
        except BaseException:
            stage.close()  # Close before deleting; Windows does not allow deleting an open file.
            temp.unlink(missing_ok=True)  # Remove incomplete output if writing fails or is interrupted.
            raise  # Report the original error to the caller.
    temp.replace(path)  # Publish only after writing and closing the complete temporary file.


def write_json(path, data):
    # Save a dict as a JSON file (safely).
    # allow_nan=False rejects NaN/infinity instead of writing nonstandard JSON numbers.
    write_result(path, lambda out: out.write(json.dumps(data, indent=2, ensure_ascii=False, allow_nan=False) + "\n"))


def write_csv(path, data, index=False):
    # Save a table as a CSV file (safely).
    # Pass index=True when booking IDs are stored in the DataFrame index and must be exported.
    # %.12g writes floating-point values with 12 significant digits, rather than full precision.
    write_result(path, lambda out: data.to_csv(out, index=index, lineterminator="\n", float_format="%.12g"))


def representations():
    """Return the named feature representations (feature lists, transforms and weights) used in the search."""
    # Build configuration dictionaries only; no preprocessing or model is fitted here.
    phase1 = json.loads(CONFIG.read_text(encoding="utf-8"))
    options = variants(phase1["baseline"])
    # References define shared measuring spaces; native representations define candidate model inputs.
    references = {"primary": phase1["reference"], "no_history": no_history_reference(phase1["reference"])}
    bounded = deepcopy(references["no_history"])  # Copy nested settings so changes do not alter the reference.
    bounded["name"] = "bounded"
    seasonal = deepcopy(bounded)
    seasonal["name"] = "seasonal"
    # Cyclical month encoding keeps December and January close; its distance contribution is reduced.
    seasonal["features"].append({"name": "ArrivalMonth", "weight": .25, "normalize_cycle": True})
    for spec in seasonal["features"]:
        if spec["name"] in {"LeadTime", "MarketSegment", "CustomerType"}:
            spec["weight"] = .25
    # Remove constant columns, then retain enough PCA components to explain at least 90% of variance.
    reduced = dict(deepcopy(options["history_none"]), name="pca90", drop_constants=True,
                   pca={"n_components": .90})
    # Reuse the earlier GMM smoke-run feature specification for the numeric alternative.
    compact = next(run["preprocessing"] for run in phase1["smoke_runs"] if run["algorithm"] == "gmm")
    native = {name: options[name] for name in ("mixed", "history_none", "history_bounded", "lead_raw")}
    native.update(bounded=bounded, seasonal=seasonal, pca90=reduced, numeric=deepcopy(compact))
    return native, references  # Candidate input definitions first, common comparison definitions second.


def configuration(algorithm, space, k, covariance="diag", reg=.01, starts=None, solver="lloyd", init=None):
    """Build one trial: a readable ID (e.g. kmeans-compact-4-lloyd-10) plus the sklearn parameters."""
    """Create a K-Means or GMM trial's settings or hyperparameters and a readable name identifying it."""
    # space names the feature representation; k is the number of clusters/components.
    # starts means independent initializations (n_init), while max_iter limits iterations per fit.
    # This helper defines a trial; it does not select or change the approved final models.
    if algorithm == "kmeans":
        starts = 10 if starts is None else starts
        init = init or "k-means++"
        name = f"kmeans-{space}-{k}-{solver}-{starts}"
        if init != "k-means++":
            name += f"-{init}"  # Distinguish trials that use a different initialization method.
        # Lloyd is the centre-update algorithm; tol controls the convergence tolerance.
        params = dict(n_clusters=k, n_init=starts, init=init, algorithm=solver, max_iter=300, tol=1e-4)
    else:
        # Callers supply either 'kmeans' or 'gmm'; this branch constructs GMM parameters.
        starts = 2 if starts is None else starts
        init = init or "kmeans"
        name = f"gmm-{space}-{k}-{covariance}-{reg:g}-{starts}"
        if init != "kmeans":
            name += f"-{init}"
        # covariance controls component shape; reg adds to covariance diagonals for numerical stability.
        # For GMM, tol controls convergence of the average log-likelihood lower bound.
        params = dict(n_components=k, covariance_type=covariance, reg_covar=reg, n_init=starts,
                      init_params=init, max_iter=200, tol=.001)
    return dict(id=name, algorithm=algorithm, representation=space, k=k,
                parameters=dict(params, random_state=SEED))


def open_population():
    """Open the saved fit/validation/test membership (built by population.py), or rebuild it."""
    #Load the saved fitting/validation/test split, or rebuild it if unavailable.
    original = POPULATION.parent / "h2-987be5f609f33094"
    try:
        # Prefer the existing membership so experiments reuse the original fitting/validation/test split.
        return Population.open(ROOT, original)
    except (PermissionError, FileNotFoundError):
        # Rebuild only for missing/inaccessible files; other validation errors are allowed to surface.
        return build_population(ROOT, POPULATION)


def scores(values, labels, ids, space, panel_ids, cached=None):
    """Silhouette (on the 3,000-booking panel), Davies-Bouldin and Calinski-Harabasz (on all rows)."""
    X = pd.DataFrame(values, index=ids)  # Keep feature rows associated with their booking IDs.
    # space is (population label, feature-space name); cached holds optional panel-to-panel distances.
    metrics, _ = internal_metrics(X, labels, panel_ids, population=space[0], space=space[1], panel_distances=cached)
    # Return just metric names and values; internal_metrics also produces provenance and coverage details.
    return {metric["metric"]: metric["value"] for metric in metrics}


class Comparison:
    """Score any set of labels in the same shared reference spaces, so different models are comparable.

    The reference preprocessors are fitted on fitting rows only. Each model is also scored in its own
    (native) space elsewhere, but only these shared spaces allow comparing different feature sets.
    """

    def __init__(self, raw, references, partition):
        # Prepare the shared views and the 3,000-booking Silhouette panel once.
        self.raw = raw
        self.partition = partition  # Describes the evaluated population; it does not create a data split.
        self.panel, self.panel_metadata = panel(raw.index, PANEL_SIZE, SEED)
        self.references = references
        self.matrices, self.distances = {}, {}
        for name, transformer in references.items():
            # The caller must fit reference preprocessors on fitting rows only; evaluation only transforms.
            matrix = pd.DataFrame(transformer.transform(raw), index=raw.index)
            self.matrices[name] = matrix
            # Cache Euclidean distances once because every model uses the same reference panel.
            dist = pairwise_distances(matrix.loc[self.panel])
            # Both distance-table axes use booking IDs so the metric can verify the exact row order.
            self.distances[name] = pd.DataFrame(dist, index=self.panel, columns=self.panel)

    def evaluate(self, labels):
        # Score one model's labels in every shared view.
        # Reuse the reference coordinates and panel; neither the model nor its labels are changed.
        return {name: scores(matrix, labels, self.raw.index, (self.partition, name), self.panel, self.distances[name])
                for name, matrix in self.matrices.items()}


def fit_model(config, matrix):
    """Fit K-Means or GMM with the trial parameters; return the model, fit seconds and any warnings."""
    #train K-Means or GMM and return the fitted model, training time and warnings.

    model = ESTIMATORS[config["algorithm"]](**config["parameters"])  # Unpack trial settings into the estimator.
    # matrix must already be preprocessed; the timer measures estimator fitting only.
    begin = perf_counter()
    with warnings.catch_warnings(record=True) as captured:
        warnings.simplefilter("always")  # Record every fit warning, including convergence warnings.
        model.fit(matrix)
    return model, perf_counter() - begin, [str(w.message) for w in captured]


def model_details(model, fit, evaluation):
    """Inertia for K-Means; BIC/AIC, log-likelihood and membership uncertainty for GMM."""
    # Collect convergence details and algorithm-specific statistics, including GMM uncertainty.
    details = {"iterations": int(model.n_iter_)}
    if hasattr(model, "inertia_"):
        # Inertia is the sum of squared distances to assigned centres on the fitting data.
        # Stopping before max_iter is used as a convergence indicator, not an exact proof.
        return dict(details, inertia=float(model.inertia_), converged=bool(model.n_iter_ < model.max_iter))
    # GMM probabilities describe membership in each component for the evaluation bookings.
    probability = pd.DataFrame(model.predict_proba(evaluation))
    _, uncertainty = membership_uncertainty(probability)
    # AIC/BIC use fitting data; score() gives mean log-likelihood on each supplied population.
    # Uncertain share counts bookings with top membership below 0.8; min_weight finds the smallest component weight.
    return dict(details, converged=bool(model.converged_), bic=float(model.bic(fit)), aic=float(model.aic(fit)),
                fit_log_likelihood=float(model.score(fit)), evaluation_log_likelihood=float(model.score(evaluation)),
                mean_max_probability=uncertainty["mean_max_probability"],
                uncertain_share=uncertainty["share_max_probability_below_0_8"],
                mean_entropy=uncertainty["mean_normalized_entropy"], min_weight=float(model.weights_.min()))


def assign(pipeline, bookings):
    """Inference: predict clusters (and GMM probabilities) for new bookings with a saved pipeline."""
    #Use an existing pipeline to predict booking clusters and, for GMM, membership probabilities.
    labels = pipeline.predict(bookings)  # Apply saved preprocessing, then predict; nothing is fitted again.
    results = pd.DataFrame({"cluster": labels}, index=bookings.index)
    if hasattr(pipeline, "predict_proba"):  # GMM supplies membership probabilities; K-Means does not.
        probabilities = pd.DataFrame(pipeline.predict_proba(bookings), index=bookings.index)
        results["max_probability"] = probabilities.max(axis=1)  # Highest component membership per booking.
        # responsibility_0, responsibility_1, ... keep each component's membership alongside the hard label.
        results = results.join(probabilities.add_prefix("responsibility_"))
    return results


def align_labels(assignments, ids):
    # Check a labels CSV (e.g. hierarchical) covers every booking once, then order it.
    if set(assignments) != {"booking_id", "cluster"}:
        raise ValueError("Expected exactly the columns booking_id and cluster")
    labels = assignments.set_index("booking_id")["cluster"]  # Use booking identity rather than CSV row position.
    # Reject repeated, missing or extra bookings before comparing algorithms.
    if not labels.index.is_unique or set(labels.index) != set(ids):
        raise ValueError("Assignments must cover the complete frozen validation cohort exactly once")
    if labels.isna().any() or not pd.api.types.is_integer_dtype(labels.dtype) or (labels < 0).any():
        raise ValueError("Cluster IDs must be nonnegative integers")
    return labels.loc[ids]  # Reorder bookings; cluster numbers themselves are not renamed.


def group_subsample(fit, lineage, seed, fraction=.8):
    """Keep a random 80% of the duplicate groups (whole groups), for the stability check."""
    groups = lineage.loc[fit.index, "group_id"]  # Look up existing duplicate groups for fitting bookings only.
    keys = groups.unique()  # Sampling units are groups, not individual booking rows.
    # The seed makes selection repeatable; replace=False prevents selecting a group more than once.
    chosen = np.random.default_rng(seed).choice(keys, size=round(len(keys) * fraction), replace=False)
    return fit.loc[groups.isin(chosen)]  # Keep every row of selected groups: 80% of groups need not be 80% of rows.


def cluster_alignment(anchor, other):
    """When we start with a different seed or random starts and fit the same model, we can get the same groups but numbered differently """
    """Match clusters by maximum total Jaccard overlap, preserving unmatched groups."""
    # Match corresponding clusters by shared membership, even when their cluster numbers differ.
    if not anchor.index.equals(other.index):
        raise ValueError("Alignment requires identical ordered booking IDs")
    """counts overlap of every pair of clusters"""
    table = pd.crosstab(anchor, other)
    # Each cell counts shared bookings; union = size of anchor group + size of other group - overlap.
    union = table.sum(axis=0).to_numpy()[None, :] + table.sum(axis=1).to_numpy()[:, None] - table.to_numpy()
    score = table.to_numpy() / union  # Jaccard similarity = overlap / union; 1 means identical membership.
    # Choose one-to-one matches maximizing TOTAL similarity, rather than choosing each match independently.
    first, second = linear_sum_assignment(score, maximize=True)
    matched = dict(zip(first, second, strict=True))  # Map table row positions to matched column positions.
    # Return one record per anchor cluster; unmatched anchor clusters get None and zero similarity.
    # Each share is that cluster's fraction of bookings in its own clustering run.
    return [{"anchor": int(label), "other": int(table.columns[matched[i]]) if i in matched else None,
             "jaccard": float(score[i, matched[i]]) if i in matched else 0,
             "anchor_share": float(table.iloc[i, :].sum() / len(anchor)),
             "other_share": float(table.iloc[:, matched[i]].sum() / len(other)) if i in matched else 0}
            for i, label in enumerate(table.index)]


def cross_partition_collisions(fit, validation):
    """Count validation rows whose model inputs exactly equal some fitting row (reduced-feature aliases)."""
    # Removing repeated fitting vectors prevents one validation booking from being counted multiple times.
    left = fit.drop_duplicates()
    # Match on every supplied feature column, regardless of booking ID; count validation rows, not unique vectors.
    # This detects exact input overlap only; it does not measure every possible form of leakage.
    matches = validation.merge(left, how="inner", on=list(fit.columns))
    return int(len(matches))


def read_json(path):
    # Load a JSON file into a dict.
    return json.loads(path.read_text(encoding="utf-8"))
