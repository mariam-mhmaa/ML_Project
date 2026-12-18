"""Run Phase 2 with fixed validation cohorts, reference spaces and compact outputs."""

from argparse import ArgumentParser
from collections import OrderedDict
from dataclasses import dataclass
from pathlib import Path
from time import perf_counter
import json
import traceback
import warnings

import joblib
import numpy as np
import pandas as pd
from scipy.spatial.distance import cdist
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from sklearn.pipeline import Pipeline
from threadpoolctl import threadpool_limits

from src.clustering.evaluation import (
    cluster_sizes, distance_contributions, internal_metrics, model_metrics, runtime_details,
)
from src.clustering.experiments import ARTIFACTS, CONFIG, POPULATIONS, REGISTRY, _csv, _frame, _path, _provenance, _space, _write
from src.clustering.profiles import booking_profiles, distinctive_characteristics
from src.clustering.registry import ExperimentRegistry
from src.preprocessing.clustering.phase2_features import no_history_reference, variants
from src.preprocessing.clustering.population import ROOT, Population, digest_json, fingerprint, panel
from src.preprocessing.clustering.transformers import BookingPreprocessor


CONFIG2 = ROOT / "src/clustering/configs/phase2.json"
OUTPUT = ROOT / "outputs/clustering/phase2"
PARTITION = "h2-987be5f609f33094"
MATRIX_CACHE_LIMIT = 2


@dataclass
class Prepared:
    preprocessor: BookingPreprocessor
    fit: pd.DataFrame
    validation: pd.DataFrame
    geometry: str
    seconds: float
    warnings: list


class Study:
    def __init__(self, output=OUTPUT):
        self.output = Path(output)
        self.output.mkdir(parents=True, exist_ok=True)
        self.config = json.loads(CONFIG2.read_text(encoding="utf-8"))
        phase1 = json.loads(CONFIG.read_text(encoding="utf-8"))
        if self.config["population"] != PARTITION:
            raise ValueError("Phase 2 requires the approved population")
        self.population = Population.open(ROOT, POPULATIONS / PARTITION)
        self.fit = self.population.load_development("fit")
        self.validation = self.population.load_development("validation")
        self.lineage = self.population.membership.set_index("booking_id")
        self.registry = ExperimentRegistry(REGISTRY)
        self.versions = _provenance(CONFIG2)
        self.versions["file_sha256"][_path(CONFIG)] = fingerprint(CONFIG)
        self.implementation = digest_json(self.versions["file_sha256"])
        self.configs = variants(phase1["baseline"])
        self.panels = {}
        for n in self.config["silhouette_panels"]:
            self.panels[n] = panel(self.validation.index, n, self.config["seed"])
        self.prepared = OrderedDict()
        self.panel_distances = OrderedDict()
        self.references = {}
        # Common geometry is fitted before any candidate results are read.
        for name, config in (("primary", phase1["reference"]), ("no_history", no_history_reference(phase1["reference"]))):
            self.references[name] = self.prepare(config, self.fit, name)
        self._freeze()

    def prepare(self, config, raw, name="native"):
        fit_hash = digest_json(raw.index.tolist())
        key = digest_json([name, self.population.metadata["version"], fit_hash, config, self.implementation])
        if key in self.prepared:
            self.prepared.move_to_end(key)
            return self.prepared[key], True
        started = perf_counter()
        with warnings.catch_warnings(record=True) as captured:
            warnings.simplefilter("always")
            pre = BookingPreprocessor(config).fit(raw)
            fit = _frame(pre, raw)
            valid = _frame(pre, self.validation)
        item = Prepared(pre, fit, valid, _space(name, pre, raw.index), perf_counter() - started,
                        pre.fit_warnings_ + [str(warning.message) for warning in captured])
        self.prepared[key] = item
        if len(self.prepared) > MATRIX_CACHE_LIMIT:
            self.prepared.popitem(last=False)
        return item, False

    def _freeze(self):
        dest = self.output / "frozen"
        dest.mkdir(exist_ok=True)
        record = {
            "population": PARTITION,
            "population_manifest_sha256": fingerprint(self.population.path / "manifest.json"),
            "fitting_ids_sha256": digest_json(self.fit.index.tolist()),
            "validation_ids_sha256": digest_json(self.validation.index.tolist()),
            "references": {name: {"geometry": item.geometry, **item.preprocessor.manifest(),
                                  "distance_contributions": distance_contributions(item.validation, item.preprocessor.output_manifest_)}
                           for name, (item, _) in self.references.items()},
            "panels": {str(n): {"ids": ids, **info} for n, (ids, info) in self.panels.items()},
        }
        manifest = dest / "reference_and_panels.json"
        if manifest.exists():
            if json.loads(manifest.read_text(encoding="utf-8")) != record:
                raise ValueError("Frozen reference geometry, manifest or panels changed")
            return
        for name, (item, _) in self.references.items():
            joblib.dump(item.preprocessor, dest / f"{name}_reference.joblib", compress=3)
        primary = self.references["primary"][0]
        pca = PCA(n_components=2, svd_solver="full").fit(primary.fit)
        ids, _ = self.panels[3000]
        coordinates = pd.DataFrame(pca.transform(primary.validation.loc[ids]), index=ids, columns=["PC1", "PC2"])
        coordinates.index.name = "booking_id"
        _csv(dest / "reference_pca_coordinates.csv", coordinates, index=True)
        _write(dest / "reference_pca.json", {"fit_rows": len(primary.fit),
                                            "explained_variance_ratio": pca.explained_variance_ratio_.tolist()})
        _write(manifest, record)

    def distances(self, item, n):
        key = (item.geometry, n)
        if key in self.panel_distances:
            self.panel_distances.move_to_end(key)
            return self.panel_distances[key]
        ids, _ = self.panels[n]
        values = item.validation.loc[ids].to_numpy()
        if len(self.panel_distances) >= 4:
            self.panel_distances.popitem(last=False)
        distances = pd.DataFrame(cdist(values, values, metric="euclidean"), index=ids, columns=ids, copy=False)
        self.panel_distances[key] = distances
        return distances

    def _latest(self, spec):
        for run_id in reversed(self.registry.run_ids()):
            history = self.registry.history(run_id)
            config = history["configuration"]
            if config.get("phase") == 2 and config.get("study_key") == spec:
                event = history["events"][-1]
                if event["status"] == "completed" and Path(ROOT / event["detail"]["paths"]["evaluation"]).is_file():
                    return event["detail"]
        return None

    def run(self, name, k, *, stage, raw=None, seed=42, n=3000, detailed=False, sampling=None):
        raw = self.fit if raw is None else raw
        config = self.configs[name]
        hyper = {**self.config["kmeans"], "n_clusters": k, "random_state": seed}
        ids, panel_info = self.panels[n]
        raw_ids_hash = digest_json(raw.index.tolist())
        settings = {
            "phase": 2, "algorithm": "kmeans", "purpose": stage, "population_version": PARTITION,
            "fit_ids_sha256": raw_ids_hash, "fit_rows": len(raw), "validation_rows": len(self.validation),
            "preprocessing": config, "representation": name, "hyperparameters": hyper, "panel": panel_info,
            "hypothesis": f"{stage}: assess {name} with K={k} and the frozen validation protocol.",
            "reference_spaces": {label: item.geometry for label, (item, _) in self.references.items()},
            "validation_ids_sha256": digest_json(self.validation.index.tolist()),
            "sampling": sampling, "tier": "detailed" if detailed else "compact",
            "provenance": self.versions,
        }
        settings["study_key"] = digest_json(settings)
        existing = self._latest(settings["study_key"])
        if existing:
            return existing
        run_id = self.registry.start(settings)
        dest = self.output / "runs" / run_id
        captured = []
        try:
            dest.mkdir(parents=True)
            _write(dest / "configuration.json", dict(settings, run_id=run_id))
            with warnings.catch_warnings(record=True) as captured:
                warnings.simplefilter("always")
                prepared, hit = self.prepare(config, raw)
                started = perf_counter()
                model = KMeans(**hyper).fit(prepared.fit.to_numpy())
                fit_seconds = perf_counter() - started
                started = perf_counter()
                labels = pd.Series(model.predict(prepared.validation.to_numpy()),
                                   index=self.validation.index, name="cluster")
                training = pd.Series(model.labels_, index=raw.index, name="cluster")
                fit_population, validation_population = f"{PARTITION}/fit", f"{PARTITION}/validation"
                scores = model_metrics(model, "kmeans", prepared.fit, prepared.validation,
                                       fit_population=fit_population, evaluation_population=validation_population,
                                       space=prepared.geometry)
                coverage = []
                if k > 1:
                    for space, geometry in [("native", prepared), *[(key, val[0]) for key, val in self.references.items()]]:
                        metrics, coverage = internal_metrics(geometry.validation, labels, ids,
                            population=validation_population, space=geometry.geometry,
                            panel_distances=self.distances(geometry, n))
                        scores.extend(dict(metric, view=space) for metric in metrics)
                score_seconds = perf_counter() - started
                profiles = booking_profiles(self.validation, labels)
                compact = distinctive_characteristics(profiles, per_cluster=8)
                selected = profiles["field"].isin(["LeadTime", "TotalNights", "TotalGuestsObserved",
                    "HasRecordedHistory", "IsRepeatedGuest", "HasParkingRequest", "HasChildrenObserved",
                    "TotalOfSpecialRequests"])
                summaries = profiles.loc[selected & profiles["statistic"].isin(["mean", "positive_share"])]
                _csv(dest / "summary_profiles.csv", pd.concat([summaries, compact]).drop_duplicates())
                paths = {"configuration": _path(dest / "configuration.json"), "evaluation": _path(dest / "evaluation.json"),
                         "summary_profiles": _path(dest / "summary_profiles.csv")}
                diagnostics = {"native_dimensions": prepared.fit.shape[1], "fit_label_count": training.nunique(),
                               "validation_label_count": labels.nunique(), "fit_cache_hit": hit,
                               "transform_build_seconds": prepared.seconds if not hit else 0.0,
                               "same_encoded_input_collisions": cross_partition_collisions(prepared.fit, prepared.validation)}
                if detailed:
                    paths.update(self.save_detail(dest, prepared, raw, training, labels, profiles, model))
            report = {"run_id": run_id, "purpose": stage, "representation": name, "k": k, "seed": seed,
                      "fit_rows": len(raw), "validation_rows": len(self.validation), "silhouette_rows": n,
                      "fit_ids_sha256": raw_ids_hash, "sampling": sampling, "metrics": scores,
                      "cluster_sizes": cluster_sizes(labels), "fit_cluster_sizes": cluster_sizes(training),
                      "silhouette_coverage": coverage, "timing_and_convergence": runtime_details(model, "kmeans", fit_seconds, score_seconds),
                      "diagnostics": diagnostics, "warnings": prepared.warnings + [str(w.message) for w in captured],
                      "categories": prepared.preprocessor.category_diagnostics(self.validation), "paths": paths}
            _write(dest / "evaluation.json", report)
            self.registry.transition(run_id, "completed", report)
            print(f"{stage} {name} k={k} seed={seed} fit={len(raw)} panel={n}: {fit_seconds:.2f}s {run_id}", flush=True)
            return report
        except BaseException as error:
            status = "failed" if isinstance(error, Exception) else "interrupted"
            self.registry.transition(run_id, status, {"error": str(error), "traceback": traceback.format_exc(),
                                                      "warnings": [str(w.message) for w in captured], "directory": _path(dest)})
            raise

    def save_detail(self, dest, prepared, raw, training, labels, profiles, model):
        for filename, assignments in (("validation_assignments.csv", labels), ("fit_assignments.csv", training)):
            lineage = self.lineage.loc[assignments.index, ["raw_record_number", "shared_train_record_number", "partition"]]
            _csv(dest / filename, lineage.join(assignments), index=True)
        _csv(dest / "validation_profiles.csv", profiles)
        _csv(dest / "fit_profiles.csv", booking_profiles(raw, training))
        _write(dest / "feature_manifest.json", prepared.preprocessor.manifest())
        _write(dest / "native_distance_contributions.json",
               distance_contributions(prepared.validation, prepared.preprocessor.output_manifest_))
        target = ARTIFACTS / "phase2" / dest.name
        target.mkdir(parents=True)
        artifact = target / "pipeline.joblib"
        joblib.dump(Pipeline([("features", prepared.preprocessor), ("model", model)]), artifact, compress=3)
        np.testing.assert_array_equal(joblib.load(artifact).predict(self.validation), labels.to_numpy())
        return {name: _path(dest / filename) for name, filename in {
            "validation_assignments": "validation_assignments.csv", "fit_assignments": "fit_assignments.csv",
            "profiles": "validation_profiles.csv", "fit_profiles": "fit_profiles.csv",
            "feature_manifest": "feature_manifest.json", "distance_contributions": "native_distance_contributions.json",
        }.items()} | {"artifact": _path(artifact), "artifact_sha256": fingerprint(artifact), "artifact_reload_verified": True}

    def summary(self):
        reports = []
        for run_id in self.registry.run_ids():
            entry = self.registry.history(run_id)
            settings = entry["configuration"]
            if settings.get("phase") != 2:
                continue
            event = entry["events"][-1]
            row = {"run_id": run_id, "stage": settings["purpose"], "representation": settings["representation"],
                   "k": settings["hyperparameters"]["n_clusters"], "seed": settings["hyperparameters"]["random_state"],
                   "fit_rows": settings["fit_rows"], "panel_rows": settings["panel"]["rows"], "tier": settings["tier"],
                   "fit_hash": settings["fit_ids_sha256"], "panel_hash": settings["panel"]["ordered_ids_sha256"],
                   "preprocessing_json": json.dumps(settings["preprocessing"], separators=(",", ":")),
                   "hyperparameters_json": json.dumps(settings["hyperparameters"], separators=(",", ":")),
                   "status": event["status"]}
            if event["status"] == "completed":
                report = event["detail"]
                row.update({f"{metric.get('view', 'fit')}_{metric['metric']}": metric["value"]
                            for metric in report.get("metrics", [])})
                row.update(report.get("timing_and_convergence", {}))
                row.update(report.get("diagnostics", {}))
                row.update(min_share=min(cluster["share"] for cluster in report["cluster_sizes"]),
                           max_share=max(cluster["share"] for cluster in report["cluster_sizes"]),
                           cluster_counts=" ".join(str(cluster["count"]) for cluster in report["cluster_sizes"]),
                           warnings=" | ".join(report["warnings"]),
                           evidence=report.get("paths", {}).get("evaluation"),
                           stability_ari_to_base=report.get("ari_to_base"))
                if row["tier"] == "stability":
                    row.update(fit_seconds=report["fit_seconds"], iterations=report["iterations"],
                               reached_iteration_cap=report["iteration_cap"],
                               sampling_seed=settings["sampling_seed"], base_run_id=settings["base_run_id"])
            else:
                row["error"] = event["detail"].get("error", event["detail"].get("reason"))
            reports.append(row)
        pd.DataFrame(reports).to_csv(self.output / "comparison.csv", index=False, lineterminator="\n")
        return pd.DataFrame(reports)


def cross_partition_collisions(fit, validation):
    """Count exact native-space matches across partitions with exact equality after hashing."""
    left = fit.drop_duplicates()
    matches = validation.merge(left, how="inner", on=list(fit.columns))
    return int(len(matches))


def main(argv=None):
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=["sweep", "features", "export"])
    args = parser.parse_args(argv)
    with threadpool_limits(limits=2):
        study = Study()
        if args.stage == "sweep":
            for k in [4, 1, 2, 3, 5, 6, 7, 8, 9, 10]:
                study.run("mixed", k, stage="baseline" if k == 4 else "cluster_count",
                          detailed=k == 4)
        if args.stage == "features":
            for name in study.configs:
                if name != "mixed":
                    try:
                        study.run(name, 4, stage="feature_screen")
                    except Exception as error:
                        print(f"feature_screen {name} failed: {error}", flush=True)
        study.summary()


if __name__ == "__main__":
    main()
