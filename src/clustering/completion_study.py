"""Targeted clustering comparison using the benchmark fit and validation rows only."""

import argparse
from itertools import product
from time import perf_counter

import numpy as np
import pandas as pd
from scipy.stats.contingency import association
from sklearn.decomposition import PCA
from sklearn.metrics import adjusted_rand_score, pairwise_distances
from threadpoolctl import threadpool_limits

from src.clustering.evaluation import cluster_sizes
from src.clustering.common import (
    Comparison, configuration, fit_model, model_details, open_population,
    representations, scores, write_csv, write_json, read_json, cluster_alignment, group_subsample,
)
from src.clustering.profiles import booking_profiles
from src.preprocessing.clustering.completion.features import completion_features, completion_references
from src.preprocessing.clustering.population import ROOT, digest_json
from src.preprocessing.clustering.transformers import BookingPreprocessor


OUTPUT = ROOT / "outputs/clustering/completion"
ARTIFACTS = ROOT / "artifacts/clustering/completion"
BENCHMARK = "64613329d2471e3e773d586559bde2753675dea7"
PROTOCOL = "h2-clustering-completion-v2"
THREADS = 2


def anchors():
    # The 4 Attempt 1 models (2 baselines + 2 old winners), re-scored as competitors.
    return [configuration("kmeans", "mixed", 4), configuration("kmeans", "bounded", 8),
            configuration("gmm", "numeric", 4, "diag", .001), configuration("gmm", "pca90", 3, "tied", .005, 4)]


def candidates():
    # All 69 trial settings of the search (33 K-Means + 36 GMM, including the 4 anchors).
    yield from anchors()
    #product means every combination 
    for name, k in product(("behaviour", "bounded_numeric", "compact", "compact_mixed", "pca3", "pca5"), range(2, 7)):
        yield configuration("kmeans", name, k)
    yield configuration("kmeans", "behaviour", 1)
    for name, k, covariance in product(("timing", "timing_party", "timing_requests", "timing_linear"), (2, 3, 4), ("diag", "full")):
        yield configuration("gmm", name, k, covariance, .005, 3)
    for name, k in product(("pca3", "pca5"), (2, 3, 4)):
        yield configuration("gmm", name, k, "tied", .005, 3)
    for k, covariance in product((3, 4), ("tied", "full")):
        yield configuration("gmm", "compact", k, covariance, .02, 3)


def category_dependence(raw, labels):
    # Cramer's V: how strongly clusters line up with market, customer type, meal, room (0 = not, 1 = fully).
    fields = ("MarketSegment", "CustomerType", "Meal", "ReservedRoomType")
    values = {}
    for field in fields:
        joint = pd.crosstab(labels, raw[field].str.strip())
        values[field] = float(association(joint.to_numpy())) if min(joint.shape) > 1 else None
    return values


def fit_prepared(fit_bookings, other_bookings, feature_spec):
    """Fit preprocessing on the fitting rows only, then transform both populations.

    Returns (preprocessor, fit_matrix, other_matrix, seconds). Fitting the imputer and
    scalers on fitting rows only keeps validation and full-cohort rows out of preprocessing.
    """
    start = perf_counter()
    #preprocessing-leakage protection: .fit() only ever sees the fit rows.
    preprocessor = BookingPreprocessor(feature_spec).fit(fit_bookings)
    return (preprocessor, preprocessor.transform(fit_bookings), preprocessor.transform(other_bookings),
            perf_counter() - start)


def validated_labels(model, matrix, bookings):
    """Predict cluster labels and index them by booking ID."""
    return pd.Series(model.predict(matrix), index=bookings.index, name="cluster")


class Study:
    """The model-selection study: fit on the 44,329 fitting rows, score on the 9,499 validation rows.

    screen    : fit and score every candidate from candidates() (69 configurations).
    stability : refit shortlisted candidates with other seeds and 80% group subsamples.
    """

    def __init__(self):
        # Load fit/validation rows, the feature sets and the shared scoring views.
        self.population = open_population()
        self.fit = self.population.load_development("fit")
        self.validation = self.population.load_development("validation")
        self.specs = completion_features(representations()[0])
        reference_specs = completion_references()
        references = {name: BookingPreprocessor(spec).fit(self.fit) for name, spec in reference_specs.items()}
        self.comparison = Comparison(self.validation, references, "reused_validation")
        audit = read_json(ROOT / "outputs/clustering/review_benchmark/freeze.json")
        self.protocol = {
            "name": PROTOCOL, "benchmark": BENCHMARK, "manifest": self.population.metadata,
            "software": audit["software"], "threads": THREADS, "references": reference_specs, "representations": self.specs,
            "screen": ["Inspect convergence, occupied clusters and sizes before score ranking.",
                       "Compare both neutral geometries, requiring practical profiles and checking category dependence.",
                       "Use native metrics and inertia or likelihood/AIC/BIC within a matched feature space.",
                       "Check shortlisted models under seed changes and whole-group 80% subsampling."],
            "validation_panel": self.comparison.panel_metadata,
            "validation_panel_ids": self.comparison.panel,
        }
        self.key = digest_json(self.protocol)

    def run(self):
        # The screen: fit every candidate on fit rows, score it on validation, collect one row each.
        write_json(OUTPUT / "protocol.json", self.protocol)
        ledger = []
        last_name = None
        for config in sorted(candidates(), key=lambda row: (row["representation"], row["algorithm"], row["k"], row["id"])):
            name, key = config["representation"], config["id"]
            # Candidates are sorted by representation, so preprocessing is refitted only when it changes.
            if last_name != name:
                preprocessor, fit_matrix, validation_matrix, preprocess_seconds = fit_prepared(
                    self.fit, self.validation, self.specs[name])
                panel = self.comparison.panel
                distance = pd.DataFrame(pairwise_distances(
                    pd.DataFrame(validation_matrix, index=self.validation.index).loc[panel]), index=panel, columns=panel)
                last_name = name
            model, elapsed, warnings = fit_model(config, fit_matrix)
            label = validated_labels(model, validation_matrix, self.validation)
            native = scores(validation_matrix, label, label.index, ("reused_validation", name), panel, distance)
            common = self.comparison.evaluate(label)
            details = model_details(model, fit_matrix, validation_matrix)
            sizes = cluster_sizes(label)
            cat = category_dependence(self.validation, label)
            metrics = dict(common, native=native)
            variance = None if preprocessor.pca_ is None else float(preprocessor.pca_.explained_variance_ratio_.sum())
            record = dict(config, fit_rows=len(fit_matrix), evaluation_rows=len(validation_matrix),
                          dimensions=fit_matrix.shape[1], sizes=sizes,
                          variance_retained=variance, fit_seconds=elapsed, preprocessing_seconds=preprocess_seconds,
                          metrics=metrics, category_cramers_v=cat, warnings=warnings, **details)
            ledger.append(record)
            print(f"{key:<42} num={common['behaviour_reference']['silhouette']} native={native['silhouette']}", flush=True)
        self.export(ledger)

    def export(self, ledger):
        # Save search.csv/json, the simple-rule controls and the PCA loadings.
        write_json(OUTPUT / "search.json", {"study_key": self.key, "runs": ledger})
        write_csv(OUTPUT / "search.csv", pd.DataFrame([
            {**{k: v for k, v in row.items() if k not in {"metrics", "parameters", "sizes", "category_cramers_v"}},
             **{f"parameter_{k}": v for k, v in row["parameters"].items()}, "min_share": min(c["share"] for c in row["sizes"]),
             "occupied": len(row["sizes"]), **{f"v_{k}": v for k, v in row["category_cramers_v"].items()},
             **{f"{space}_{metric}": val for space, values in row["metrics"].items() for metric, val in values.items()}}
            for row in ledger]))
        market = self.validation.MarketSegment.str.strip()
        major = market.value_counts().loc[lambda x: x >= .03 * len(market)].index
        market_rule = pd.Series(pd.factorize(market.where(market.isin(major), "Other"), sort=True)[0], index=market.index)
        lead = pd.to_numeric(self.validation.LeadTime)
        lead_rule = pd.Series(np.digitize(lead, [7, 30, 90]), index=lead.index)
        write_json(OUTPUT / "rule_controls.json", {
            name: {"metrics": self.comparison.evaluate(label), "sizes": cluster_sizes(label)}
            for name, label in (("market_segment", market_rule), ("lead_time_bands", lead_rule))})
        projection = {}
        for name, spec in (("benchmark_primary", representations()[1]["primary"]),
                           ("completion_mixed", completion_references()["mixed_reference"])):
            preprocessor = BookingPreprocessor(spec).fit(self.fit)
            pca = PCA(n_components=2, svd_solver="full").fit(preprocessor.transform(self.fit))
            fields = pd.Series([entry["conceptual_feature"] for entry in preprocessor.manifest()["output_columns"]])
            squared = pd.DataFrame(pca.components_.T ** 2, columns=["pc1", "pc2"]).groupby(fields).sum()
            projection[name] = {"fitting_rows": len(self.fit), "variance": pca.explained_variance_ratio_.tolist(),
                                "squared_loading_share_by_field": squared.to_dict(orient="index")}
        write_json(OUTPUT / "projection_loadings.json", projection)

    def stability(self, selected):
        """For each selected candidate: 3 refits with other seeds and 3 refits on 80% of the
        duplicate groups. Agreement with the original labels is measured by ARI and Jaccard."""
        archive = read_json(OUTPUT / "search.json")
        if archive["study_key"] != self.key:
            raise ValueError("Run the current development screen before stability")
        options = {row["id"]: row for row in archive["runs"]}
        lineage = self.population.membership.set_index("booking_id")
        files = OUTPUT / "stability"
        for key in selected:
            trial = options[key]
            spec = self.specs[trial["representation"]]
            _, fit_matrix, validation_matrix, _ = fit_prepared(self.fit, self.validation, spec)
            model, _, _ = fit_model(trial, fit_matrix)
            label = validated_labels(model, validation_matrix, self.validation)
            rows = []
            for seed, mode in product((17, 31, 73), ("seed", "sample")):
                if mode == "seed":    # same data, different random start
                    variant = dict(trial, parameters=dict(trial["parameters"], random_state=seed))
                    other_fit, other_validation = fit_matrix, validation_matrix
                else:                 # same settings, 80% of the duplicate groups
                    variant = trial
                    _, other_fit, other_validation, _ = fit_prepared(
                        group_subsample(self.fit, lineage, seed), self.validation, spec)
                other, _, warnings = fit_model(variant, other_fit)
                labels = validated_labels(other, other_validation, self.validation)
                matches = cluster_alignment(label, labels)
                rows.append(dict(seed=seed, kind=mode, ari=float(adjusted_rand_score(label, labels)),
                                 min_jaccard=min(c["jaccard"] for c in matches), matches=matches, warnings=warnings))
            write_json(files / f"{key}.json", {"study_key": self.key, "id": key, "runs": rows})
            write_csv(files / f"{key}-profiles.csv", booking_profiles(self.validation, label))
            print(f"{key} minimum ARI={min(r['ari'] for r in rows):.3f}", flush=True)


def main(argv=None):
    # Command line: screen | stability <ids> | export.
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("screen", "stability", "export"))
    parser.add_argument("ids", nargs="*")
    args = parser.parse_args(argv)
    with threadpool_limits(limits=THREADS):
        study = Study()
        if args.stage == "screen":
            study.run()
        elif args.stage == "stability":
            study.stability(args.ids)
        else:
            archive = read_json(OUTPUT / "search.json")
            if archive["study_key"] != study.key:
                raise ValueError("Export requires the current development study")
            study.export(archive["runs"])


if __name__ == "__main__":
    main()
