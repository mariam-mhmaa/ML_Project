"""Run reproducible development experiments with immutable run-scoped evidence."""

from argparse import ArgumentParser
from importlib.metadata import version
from pathlib import Path
from time import perf_counter
import json
import platform
import subprocess
import traceback
import warnings

import joblib
import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.mixture import GaussianMixture
from sklearn.pipeline import Pipeline
from threadpoolctl import threadpool_info, threadpool_limits

from src.clustering.evaluation import (
    cluster_sizes, distance_contributions, internal_metrics, membership_uncertainty, model_metrics,
    prepared_frame, runtime_details, validate_probabilities,
)
from src.clustering.profiles import booking_profiles, distinctive_characteristics
from src.clustering.registry import ExperimentRegistry
from src.preprocessing.clustering.population import ROOT, Population, build_population, digest_json, fingerprint, panel
from src.preprocessing.clustering.transformers import BookingPreprocessor


CONFIG = ROOT / "src/clustering/configs/phase1.json"
EVIDENCE = ROOT / "outputs/clustering/phase1"
REGISTRY = ROOT / "outputs/clustering/experiments/registry.sqlite3"
POPULATIONS = ROOT / "data/preprocessed/clustering"
ARTIFACTS = ROOT / "artifacts/clustering"
ESTIMATORS = {"kmeans": KMeans, "gmm": GaussianMixture}


def _path(path):
    return path.resolve().relative_to(ROOT).as_posix() if path.resolve().is_relative_to(ROOT) else path.as_posix()


def _write(path, data):
    with path.open("x", encoding="utf-8") as stream:
        json.dump(data, stream, indent=2, ensure_ascii=False, allow_nan=False)
        stream.write("\n")


def _csv(path, table, index=False):
    table.to_csv(path, mode="x", index=index, lineterminator="\n", float_format="%.12g")


def _frame(preprocessor, raw):
    return prepared_frame(preprocessor.transform(raw), raw.index, preprocessor.get_feature_names_out())


def _space(name, preprocessor, fit_ids):
    # Versions, fitted preprocessing statistics, and ordered fitting IDs define a geometry.
    if preprocessor.fit_ids_hash_ != joblib.hash(list(fit_ids)):
        raise ValueError("Preprocessor fitting IDs differ from the declared fitting records")
    return f"{name}:{digest_json([joblib.hash(preprocessor), preprocessor.fit_ids_hash_, version('scikit-learn')])}"


def _provenance(config_path):
    files = [*Path(__file__).parent.glob("*.py"),
             ROOT / "src/preprocessing/shared.py",
             *(ROOT / "src/preprocessing/clustering").glob("*.py"), config_path]
    return {"git_head": subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip(),
            "file_sha256": {_path(path): fingerprint(path) for path in sorted(set(files))},
            "python": platform.python_version(),
            "versions": {key: version(key) for key in ("scikit-learn", "numpy", "pandas", "scipy", "joblib", "threadpoolctl")}}


def _diagnose_model(model, algorithm, fit):
    if algorithm == "kmeans":
        return {"fit_label_count": int(np.unique(model.predict(fit)).size)}
    cov = model.covariances_
    variances = np.linalg.eigvalsh(cov) if model.covariance_type in {"tied", "full"} else cov
    return {"covariance_type": model.covariance_type, "minimum_variance_or_eigenvalue": float(np.min(variances)),
            "global_max_over_min_variance": float(np.max(variances) / np.min(variances)),
            "mixture_weights": model.weights_.tolist()}


def run_experiment(registry, population, run, reference, evidence_path, artifacts_path, provenance):
    """Fit on manifest fit IDs, predict on manifest validation IDs and preserve results."""
    algorithm = run["algorithm"]
    if algorithm not in ESTIMATORS:
        raise ValueError(f"Unsupported clustering algorithm {algorithm}")
    fit_ids, fit_panel = panel(population.ids("fit"), run["fit_rows"], run["fit_seed"])
    eval_ids, eval_panel = panel(population.ids("validation"), run["validation_rows"], run["evaluation_seed"])
    score_ids, score_panel = panel(eval_ids, run["silhouette_rows"], run["silhouette_seed"])
    pop_name = population.metadata["version"]
    fit_name, eval_name = f"{pop_name}/fit", f"{pop_name}/validation"
    recorded = {**run, "population_version": pop_name, "population_manifest": _path(population.path / "manifest.json"),
                "fit_partition": fit_name, "evaluation_partition": eval_name,
                "fit_panel": fit_panel, "evaluation_panel": eval_panel, "silhouette_panel": score_panel,
                "reference_config": reference.config_, "reference_space": _space("reference", reference, population.ids("fit")),
                "provenance": provenance}
    run_id = registry.start(recorded)
    output = evidence_path / run_id
    captured = []
    try:
        output.mkdir(parents=True)
        paths = {"configuration": _path(output / "configuration.json"), "evaluation": _path(output / "evaluation.json"),
                 "output_directory": _path(output), "profiles": _path(output / "profiles.csv"),
                 "assignments": _path(output / "assignments.csv")}
        _write(output / "configuration.json", dict(recorded, run_id=run_id, paths=paths))
        _write(output / "panels.json", {"fit": fit_ids, "validation": eval_ids, "silhouette": score_ids})
        with warnings.catch_warnings(record=True) as captured, threadpool_limits(limits=run.get("threads", 2)):
            warnings.simplefilter("always")
            raw_fit = population.load_development("fit", fit_ids)
            raw_evaluation = population.load_development("validation", eval_ids)
            started = perf_counter()
            preprocess = BookingPreprocessor(run["preprocessing"]).fit(raw_fit)
            fit = _frame(preprocess, raw_fit)
            model = ESTIMATORS[algorithm](**run["hyperparameters"]).fit(fit.to_numpy())
            fit_seconds = perf_counter() - started
            started = perf_counter()
            native = _frame(preprocess, raw_evaluation)
            ref = _frame(reference, raw_evaluation)
            predictions = model.predict(native.to_numpy())
            labels = pd.Series(predictions, index=native.index, name="cluster")
            native_space = _space("native", preprocess, fit_ids)
            native_scores, coverage = internal_metrics(native, labels, score_ids, population=eval_name, space=native_space)
            ref_scores, _ = internal_metrics(ref, labels, score_ids, population=eval_name, space=recorded["reference_space"])
            metrics = native_scores + ref_scores + model_metrics(model, algorithm, fit, native,
                                                                 fit_population=fit_name, evaluation_population=eval_name,
                                                                 space=native_space)
            sizes = cluster_sizes(labels)
            probs, uncertainty = None, None
            if algorithm == "gmm":
                probs = pd.DataFrame(model.predict_proba(native.to_numpy()), index=native.index,
                                     columns=range(model.n_components))
                validate_probabilities(probs, labels)
                per_booking, uncertainty = membership_uncertainty(probs)
                if run["save_artifact"]:
                    _csv(output / "membership_probabilities.csv", probs.add_prefix("component_").join(per_booking), index=True)
            profiles = booking_profiles(raw_evaluation, labels, probs)
            timings = runtime_details(model, algorithm, fit_seconds, perf_counter() - started)
            diagnostics = _diagnose_model(model, algorithm, fit.to_numpy())
            diagnostics["validation_label_count"] = len(sizes)
            diagnostics["native_dimensions"] = native.shape[1]
            diagnostics["reference_dimensions"] = ref.shape[1]
            artifact = None
            if run["save_artifact"]:
                directory = artifacts_path / run_id
                directory.mkdir(parents=True)
                artifact_path = directory / "pipeline.joblib"
                joblib.dump(Pipeline([("features", preprocess), ("model", model)]), artifact_path, compress=3)
                restored = joblib.load(artifact_path)
                np.testing.assert_array_equal(restored.predict(raw_evaluation), predictions)
                if probs is not None:
                    np.testing.assert_allclose(restored.predict_proba(raw_evaluation), probs.to_numpy(),
                                               rtol=1e-12, atol=1e-12)
                artifact = {"path": _path(artifact_path), "sha256": fingerprint(artifact_path),
                            "predictions_round_trip": True, "probabilities_round_trip": probs is not None}
            thread_counts = [{"library": info["internal_api"], "threads": info["num_threads"]}
                             for info in threadpool_info()]
        identifiers = population.membership.set_index("booking_id").loc[eval_ids,
                            ["raw_record_number", "shared_train_record_number", "partition"]]
        _csv(output / "assignments.csv", identifiers.join(labels), index=True)
        _csv(output / "profiles.csv", profiles)
        _csv(output / "distinctive_characteristics.csv", distinctive_characteristics(profiles))
        _write(output / "feature_manifest.json", preprocess.manifest())
        _write(output / "categorical_diagnostics.json", preprocess.category_diagnostics(raw_evaluation))
        report = {"run_id": run_id, "purpose": run["purpose"], "hypothesis": run["hypothesis"],
                  "metrics": metrics, "cluster_sizes": sizes, "silhouette_coverage": coverage,
                  "timing_and_convergence": timings, "model_diagnostics": diagnostics, "uncertainty": uncertainty,
                  "warnings": preprocess.fit_warnings_ + [str(warning.message) for warning in captured],
                  "threads": thread_counts, "artifact": artifact, "paths": paths}
        _write(output / "evaluation.json", report)
        registry.transition(run_id, "completed", report)
        return report
    except BaseException as error:
        detail = {"type": type(error).__name__, "error": str(error), "traceback": traceback.format_exc(),
                  "warnings": [str(warning.message) for warning in captured], "output_directory": _path(output)}
        status = "interrupted" if isinstance(error, (KeyboardInterrupt, SystemExit)) else "failed"
        registry.transition(run_id, status, detail)
        if output.is_dir():
            _write(output / "error.json", detail)
        raise


def reference_audit(population, config, evidence_path):
    """Fit the provisional reference on all fitting rows and inspect fixed validation pairs."""
    evidence_path.mkdir(parents=True, exist_ok=True)
    raw_fit = population.load_development("fit")
    baseline = BookingPreprocessor(config["baseline"]).fit(raw_fit)
    reference = BookingPreprocessor(config["reference"]).fit(raw_fit)
    ids, specification = panel(population.ids("validation"), 2_000, 42)
    raw_validation = population.load_development("validation", ids)
    prepared = _frame(reference, raw_validation)
    proposals = {
        "baseline": {"fitted_rows": len(raw_fit), **baseline.manifest(),
                     "validation_category_coverage": baseline.category_diagnostics(raw_validation)},
        "reference": {"fitted_rows": len(raw_fit), **reference.manifest(), "validation_panel": specification,
                      "space": _space("reference", reference, population.ids("fit")),
                      "validation_category_coverage": reference.category_diagnostics(raw_validation),
                      "validation_distance_contributions": distance_contributions(prepared, reference.output_manifest_)},
    }
    suffix = digest_json([population.metadata["version"], config["baseline"], config["reference"],
                          proposals["reference"]["space"]])[:12]
    output = evidence_path / f"reference_audit_{suffix}.json"
    if output.exists():
        if json.loads(output.read_text(encoding="utf-8")) != proposals:
            raise ValueError("Existing reference audit conflicts with the current fitting result")
    else:
        _write(output, proposals)
    return reference, output


def main(argv=None):
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=["population", "smoke", "audit", "registry", "mark-interrupted", "invalidate"])
    parser.add_argument("--config", type=Path, default=CONFIG)
    parser.add_argument("--population", type=Path)
    parser.add_argument("--run-id")
    parser.add_argument("--reason")
    parser.add_argument("--replacement-run-id")
    args = parser.parse_args(argv)
    if args.action in {"registry", "mark-interrupted", "invalidate"}:
        registry = ExperimentRegistry(REGISTRY)
        if args.action == "registry":
            print(json.dumps(registry.history(args.run_id) if args.run_id else registry.run_ids(), indent=2))
        elif not args.run_id or not args.reason:
            parser.error("Specify --run-id and --reason")
        else:
            detail = {"reason": args.reason, "replacement_run_id": args.replacement_run_id}
            registry.transition(args.run_id, "interrupted" if args.action == "mark-interrupted" else "invalidated", detail)
        return
    population = Population.open(ROOT, args.population) if args.population else build_population(ROOT, POPULATIONS)
    print(f"{_path(population.path)} {population.metadata['partition_counts']}", flush=True)
    if args.action == "population":
        return
    config = json.loads(args.config.read_text(encoding="utf-8"))
    reference, output = reference_audit(population, config, EVIDENCE)
    print(_path(output), flush=True)
    if args.action == "audit":
        return
    registry = ExperimentRegistry(REGISTRY)
    provenance = {"configuration_path": _path(args.config), **_provenance(args.config)}
    for run in config["smoke_runs"]:
        result = run_experiment(registry, population, run, reference, EVIDENCE / "runs", ARTIFACTS, provenance)
        print(f"{run['algorithm']} smoke {result['run_id']} at {result['paths']['evaluation']}", flush=True)


if __name__ == "__main__":
    main()
