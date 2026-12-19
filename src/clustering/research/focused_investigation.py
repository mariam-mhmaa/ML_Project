"""Focused, supplementary parameter experiments on the approved development split.

This entry point never replaces a saved model or reads cancellation outcomes.
Run screen, extend, then stability. Existing matching trials can be reused.
"""
import argparse
from copy import deepcopy
from itertools import product

import numpy as np
import pandas as pd
from sklearn.metrics import adjusted_rand_score, pairwise_distances
from threadpoolctl import threadpool_limits

from src.clustering.common import (
    Comparison, cluster_alignment, configuration, fit_model, group_subsample,
    open_population, read_json, scores, write_csv, write_json,
)
from src.clustering.completion import verify_freeze
from src.clustering.evaluation import cluster_sizes
from src.clustering.profiles import _profile_frame
from src.preprocessing.clustering.population import ROOT, digest_json, fingerprint
from src.preprocessing.clustering.transformers import BookingPreprocessor


OUTPUT = ROOT / "outputs/clustering/final_investigation"
SPACES = ("behaviour_reference", "mixed_reference", "native")
COUNT_METRICS = ("silhouette", "davies_bouldin", "calinski_harabasz")


def trial_configuration(algorithm, count, *, starts=None, init=None, covariance="diag", regularization=.005):
    representation = "compact" if algorithm == "kmeans" else "timing"
    if algorithm == "gmm" and starts is None:
        starts = 3
    return configuration(algorithm, representation, count, starts=starts,
                         init=init, covariance=covariance, reg=regularization)


class Investigation:
    """Keep one shared validation panel and a small cache of fitted transforms."""

    def __init__(self):
        self.frozen = verify_freeze()
        self.protocol = self.frozen["development_protocol"]
        self.population = open_population()
        self.fitting = self.population.load_development("fit")
        self.validation = self.population.load_development("validation")
        references = {name: BookingPreprocessor(spec).fit(self.fitting)
                      for name, spec in self.protocol["references"].items()}
        self.comparison = Comparison(self.validation, references, "reused_validation")
        assert self.comparison.panel == self.protocol["validation_panel_ids"]
        path = OUTPUT / "trials.json"
        self.trials = read_json(path) if path.exists() else {}
        self.executions = read_json(OUTPUT / "executions.json") if (OUTPUT / "executions.json").exists() else []
        self.prepared = {}
        self.previous = read_json(ROOT / "outputs/clustering/completion/search.json")["runs"]
        self.native_distance_key = None
        self.native_distances = None

    def prepare(self, spec):
        key = digest_json(spec)
        if key not in self.prepared:
            preprocessing = BookingPreprocessor(spec).fit(self.fitting)
            self.prepared[key] = (preprocessing, preprocessing.transform(self.fitting), preprocessing.transform(self.validation))
        preprocessing, fitting_values, validation_values = self.prepared[key]
        if self.native_distance_key != key:
            panel_values = pd.DataFrame(validation_values, index=self.validation.index).loc[self.comparison.panel]
            self.native_distances = pd.DataFrame(pairwise_distances(panel_values),
                index=self.comparison.panel, columns=self.comparison.panel)
            self.native_distance_key = key
        return preprocessing, fitting_values, validation_values

    def record_execution(self, identifier, stage, elapsed, fitting_rows, seed):
        self.executions.append(dict(id=identifier, stage=stage, fit_seconds=elapsed,
                                    fit_rows=fitting_rows, seed=seed))

    def evaluate(self, config, stage, *, spec=None, suffix=""):
        identifier = config["id"] + suffix
        spec = deepcopy(spec or self.protocol["representations"][config["representation"]])
        if identifier in self.trials:
            cached = self.trials[identifier]
            if cached["config"] != config or cached["preprocessing"] != spec:
                raise ValueError(f"Cached trial settings differ: {identifier}")
            if stage not in cached["stages"]:
                cached["stages"].append(stage)
            return cached
        reused = next((row for row in self.previous if row["algorithm"] == config["algorithm"]
            and row["representation"] == config["representation"] and row["parameters"] == config["parameters"]
            and spec == self.protocol["representations"][row["representation"]]), None)
        if reused is not None:
            result = deepcopy(reused)
            result.update(id=identifier, config=deepcopy(config), preprocessing=spec, stages=[stage],
                          origin="Reused matching completion trial; same partitions, transforms and panels")
        else:
            _, fitting_values, validation_values = self.prepare(spec)
            model, elapsed, warnings = fit_model(config, fitting_values)
            self.record_execution(identifier, stage, elapsed, len(self.fitting), config["parameters"]["random_state"])
            labels = pd.Series(model.predict(validation_values), index=self.validation.index)
            quality = self.comparison.evaluate(labels)
            quality["native"] = scores(validation_values, labels, labels.index,
                ("reused_validation", config["representation"]), self.comparison.panel, self.native_distances)
            result = dict(id=identifier, config=deepcopy(config), algorithm=config["algorithm"],
                representation=config["representation"], k=config["k"], parameters=config["parameters"],
                preprocessing=spec, stages=[stage], origin="Executed supplementary trial", fit_rows=len(self.fitting),
                evaluation_rows=len(self.validation), dimensions=fitting_values.shape[1], fit_seconds=elapsed,
                iterations=int(model.n_iter_), warnings=warnings, sizes=cluster_sizes(labels), metrics=quality)
            if config["algorithm"] == "kmeans":
                result.update(converged=bool(model.n_iter_ < config["parameters"]["max_iter"]), inertia=float(model.inertia_))
            else:
                probability = model.predict_proba(validation_values)
                entropy = float((-(probability * np.log(np.maximum(probability, 1e-300))).sum(axis=1) / np.log(config["k"])).mean()) if config["k"] > 1 else 0.
                result.update(converged=bool(model.converged_), aic=float(model.aic(fitting_values)),
                    bic=float(model.bic(fitting_values)), fit_log_likelihood=float(model.score(fitting_values)),
                    evaluation_log_likelihood=float(model.score(validation_values)), mean_entropy=entropy,
                    mean_max_probability=float(probability.max(axis=1).mean()),
                    uncertain_share=float((probability.max(axis=1) < .8).mean()), min_weight=float(model.weights_.min()))
        self.trials[identifier] = result
        values = result["metrics"]["behaviour_reference"]["silhouette"]
        print(f"{identifier}: behaviour SS={values}; origin={result['origin'][:8]}", flush=True)
        self.save()
        return result

    def save(self):
        write_json(OUTPUT / "trials.json", self.trials)
        write_json(OUTPUT / "executions.json", self.executions)
        rows = []
        for row in self.trials.values():
            flattened = {key:row.get(key) for key in ["id", "algorithm", "representation", "k", "fit_rows", "evaluation_rows", "dimensions", "fit_seconds", "iterations", "converged", "inertia", "aic", "bic", "evaluation_log_likelihood", "mean_entropy", "mean_max_probability", "uncertain_share", "min_weight", "origin"]}
            flattened.update(stages=" | ".join(row["stages"]), occupied=len(row["sizes"]),
                min_share=min(group["share"] for group in row["sizes"]), warnings=" | ".join(row["warnings"]),
                **{f"parameter_{key}":value for key,value in row["parameters"].items()},
                **{f"{space}_{name}":value for space,quality in row["metrics"].items() for name,value in quality.items()})
            weights = {field["name"]:field.get("weight",1) for field in row["preprocessing"]["features"]}
            flattened.update(request_weight=weights.get("TotalOfSpecialRequests"), weekend_weight=weights.get("WeekendRatio"))
            rows.append(flattened)
        write_csv(OUTPUT / "search.csv", pd.DataFrame(rows))
        write_csv(OUTPUT / "executions.csv", pd.DataFrame(self.executions))

    def screen(self):
        write_json(OUTPUT / "protocol.json", dict(
            baseline_git_commit="ed3bc46ac6a6c911fdd1fdd8ef6c9c49f44ee483",
            freeze_sha256=fingerprint(ROOT / "outputs/clustering/completion/freeze.json"),
            fit_rows=len(self.fitting), validation_rows=len(self.validation), panel=self.comparison.panel_metadata,
            representations=self.protocol["representations"], references=self.protocol["references"],
            kmeans_space=dict(n_clusters=list(range(2,11)), init=["k-means++","random"], n_init=[1,10,20], algorithm=["lloyd"], max_iter=300, tol=.0001, random_state=42),
            gmm_space=dict(n_components=list(range(1,9)), covariance_type=["full","diag","tied","spherical"], reg_covar=[.0001,.001,.005,.01], n_init=[3], init_params=["kmeans"], max_iter=200, tol=.001, random_state=42),
            stages=["Cluster/component counts at approved remaining settings", "K-Means initialization on justified coarse and approved counts; GMM regularization on interpretable and metric-extreme tuples", "One-factor weight controls", "Small shortlisted seed/group-subsample checks"],
            outcome_information_used=False, approved_models_replaced=False,
            metric_note="Reused validation only. Native metrics and density criteria compare compatible representations. One-component clustering metrics are not applicable.",
            weight_note="Weights are squared-distance contributions; coordinates multiply by sqrt(weight)."))
        for algorithm in ["kmeans","gmm"]:
            baseline = self.frozen["models"][f"{algorithm}_baseline"]
            self.evaluate(baseline, "A_original_baseline")
            same_features = deepcopy(baseline)
            same_features["representation"] = "compact" if algorithm == "kmeans" else "timing"
            same_features["id"] = f"{algorithm}-same-feature-baseline"
            self.evaluate(same_features, "B_same_feature_baseline")
        for count in range(2,11):
            self.evaluate(trial_configuration("kmeans",count), "kmeans_count")
        for count,covariance in product(range(1,9), ["spherical","diag","tied","full"]):
            self.evaluate(trial_configuration("gmm",count,starts=3,covariance=covariance), "gmm_count_covariance")
        self.save()

    def extend(self):
        # Counts 2 and 3 test coarser segmentations; 4 preserves approved detail.
        for count, init, starts in product([2,3,4], ["k-means++","random"], [1,10,20]):
            self.evaluate(trial_configuration("kmeans",count,starts=starts,init=init), "kmeans_initialization")
        gmm_rows = [row for row in self.trials.values() if "gmm_count_covariance" in row["stages"]
                    and row["k"]>1 and row["converged"] and len(row["sizes"])==row["k"]]
        tuples = {(2,"diag"),(2,"full")}
        leaders = {}
        for space in ["behaviour_reference","mixed_reference"]:
            leader = max(gmm_rows,key=lambda row:row["metrics"][space]["silhouette"])
            tuples.add((leader["k"],leader["parameters"]["covariance_type"]))
            leaders[space+"_silhouette"] = leader["id"]
        density = min(gmm_rows,key=lambda row:row["bic"])
        tuples.add((density["k"],density["parameters"]["covariance_type"]))
        leaders["bic"] = density["id"]
        write_json(OUTPUT / "stage_rationale.json", dict(kmeans_counts=[2,3,4],
            kmeans_reason="Coarser operational resolutions versus approved four-group detail; broad count screen still covers 2–10.",
            gmm_pairs=sorted(tuples), gmm_leaders=leaders,
            gmm_reason="Approved diagonal pair, full covariance at the same count, and separate common-Silhouette/density extrema. No combined selection score or cluster-share cutoff."))
        for count,covariance in sorted(tuples):
            for regularization in [.0001,.001,.005,.01]:
                self.evaluate(trial_configuration("gmm",count,starts=3,covariance=covariance,regularization=regularization), "gmm_regularization")
        approved = self.frozen["models"]["kmeans_optimized"]
        for field,weight in product(["TotalOfSpecialRequests","WeekendRatio"],[.5,1.]):
            spec = deepcopy(self.protocol["representations"]["compact"])
            for feature in spec["features"]:
                if feature["name"]==field: feature["weight"]=weight
            self.evaluate(approved,"weight_one_factor",spec=spec,suffix=f"-{field}-{weight:g}")
        self.save()
        self.coverage()

    def coverage(self):
        rows=[]
        for algorithm, choices in [("kmeans",product(range(2,11),["k-means++","random"],[1,10,20])),
                                    ("gmm",product(range(1,9),["spherical","diag","tied","full"],[.0001,.001,.005,.01]))]:
            for count,option,value in choices:
                config = trial_configuration(algorithm,count,starts=value,init=option) if algorithm=="kmeans" else trial_configuration(algorithm,count,starts=3,covariance=option,regularization=value)
                row=self.trials.get(config["id"])
                rows.append(dict(algorithm=algorithm,id=config["id"],investigated=row is not None,
                    stages=" | ".join(row["stages"]) if row else "Not investigated",
                    **{f"parameter_{name}":value for name,value in config["parameters"].items()}))
        write_csv(OUTPUT / "search_coverage.csv",pd.DataFrame(rows))

    def weight_profiles(self):
        """Interpret the already-scored one-factor controls; do not add settings."""
        identifiers = ["kmeans-compact-4-lloyd-10"]
        identifiers.extend(row["id"] for row in self.trials.values()
                           if "weight_one_factor" in row["stages"])
        profiles = []
        comparisons = []
        anchor_labels = None
        raw = _profile_frame(self.validation)
        for identifier in identifiers:
            trial = self.trials[identifier]
            _, fitting_values, validation_values = self.prepare(trial["preprocessing"])
            model, elapsed, _ = fit_model(trial["config"], fitting_values)
            self.record_execution(identifier, "weight_profile_refit", elapsed, len(fitting_values), 42)
            labels = pd.Series(model.predict(validation_values), index=self.validation.index)
            if anchor_labels is None:
                anchor_labels = labels
            comparisons.append(dict(id=identifier,
                ari_to_approved=float(adjusted_rand_score(anchor_labels, labels))))
            for cluster in sorted(labels.unique()):
                group = raw.loc[labels.eq(cluster)]
                profile = dict(id=identifier, cluster=int(cluster), bookings=len(group),
                               share=len(group) / len(raw))
                for field in ["LeadTime", "TotalNights", "TotalGuestsObserved", "TotalOfSpecialRequests"]:
                    profile[field + "_mean"] = float(group[field].mean())
                profiles.append(profile)
        write_csv(OUTPUT / "weight_profiles.csv", pd.DataFrame(profiles))
        write_csv(OUTPUT / "weight_partition_changes.csv", pd.DataFrame(comparisons))
        self.save()

    def stability(self, identifiers):
        records = []
        profiles = []
        for identifier in identifiers:
            trial = self.trials[identifier]
            _, fitting_values, validation_values = self.prepare(trial["preprocessing"])
            anchor, elapsed, _ = fit_model(trial["config"], fitting_values)
            self.record_execution(identifier, "shortlist_profiles_and_anchor", elapsed, len(fitting_values), 42)
            labels = pd.Series(anchor.predict(validation_values), index=self.validation.index)
            # Verify that cached historical metrics really remain comparable.
            actual=self.comparison.evaluate(labels)
            for space in self.comparison.references:
                for metric in COUNT_METRICS:
                    np.testing.assert_allclose(actual[space][metric],trial["metrics"][space][metric],rtol=0,atol=1e-9)
            raw=_profile_frame(self.validation)
            for cluster in sorted(labels.unique()):
                group=raw.loc[labels.eq(cluster)]
                row=dict(id=identifier,cluster=int(cluster),bookings=len(group),share=len(group)/len(raw))
                for field in ["LeadTime","TotalNights","TotalGuestsObserved","TotalOfSpecialRequests"]:
                    row[field+"_mean"]=float(group[field].mean());row[field+"_median"]=float(group[field].median())
                profiles.append(row)
            old_path=ROOT/"outputs/clustering/completion/stability"/(identifier+".json")
            if old_path.exists() and "weight_one_factor" not in trial["stages"]:
                old=read_json(old_path)
                for run in old["runs"]:
                    records.append(dict(id=identifier,kind=run["kind"],seed=run["seed"],ari=run["ari"],
                        min_jaccard=run["min_jaccard"],origin="Reused matching original stability study"))
                continue
            for seed,kind in product([17,31,73],["seed","sample"]):
                config = deepcopy(trial["config"])
                config["parameters"]["random_state"] = seed
                if kind=="sample":
                    subset=group_subsample(self.fitting,self.population.membership.set_index("booking_id"),seed)
                    transform=BookingPreprocessor(trial["preprocessing"]).fit(subset)
                    subset_fitting_values = transform.transform(subset)
                    subset_validation_values = transform.transform(self.validation)
                else:
                    subset_fitting_values = fitting_values
                    subset_validation_values = validation_values
                model, seconds, warnings = fit_model(config, subset_fitting_values)
                self.record_execution(identifier, "stability_" + kind, seconds, len(subset_fitting_values), seed)
                predicted = pd.Series(model.predict(subset_validation_values), index=self.validation.index)
                matches = cluster_alignment(labels, predicted)
                records.append(dict(id=identifier,kind=kind,seed=seed,ari=float(adjusted_rand_score(labels,predicted)),
                    min_jaccard=min(row["jaccard"] for row in matches),origin="Executed supplementary stability",warnings=" | ".join(warnings)))
        write_csv(OUTPUT / "stability.csv",pd.DataFrame(records))
        write_csv(OUTPUT / "shortlist_profiles.csv",pd.DataFrame(profiles))
        write_json(OUTPUT / "shortlist.json",dict(ids=identifiers,approved_replacements=False,
            outcome_labels_used=False,selection_note="These are review candidates, not final approved replacements."))
        self.save()


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage",choices=["screen","extend","stability","weight-profiles"])
    parser.add_argument("ids",nargs="*")
    args=parser.parse_args()
    with threadpool_limits(limits=2):
        study=Investigation()
        if args.stage=="screen":study.screen()
        elif args.stage=="extend":study.extend()
        elif args.stage=="weight-profiles":study.weight_profiles()
        else:study.stability(args.ids)
        verify_freeze()


if __name__=="__main__":
    main()
