"""Freeze configuration choices, fit the full eligible cohort and restore saved models."""

import argparse
from datetime import datetime, timezone
import json
from pathlib import Path
from time import perf_counter

import joblib
import numpy as np
import pandas as pd
from sklearn.decomposition import PCA
from sklearn.metrics import adjusted_rand_score
from sklearn.pipeline import Pipeline
from threadpoolctl import threadpool_limits

from src.clustering.completion_study import ARTIFACTS, BENCHMARK, OUTPUT, PROTOCOL, THREADS, fit_prepared, validated_labels
from src.clustering.evaluation import cluster_sizes, membership_uncertainty
from src.clustering.final_cli import assign
from src.clustering.final_evaluation import read_json
from src.clustering.final_study import BASELINES, Comparison, fit_model, model_details, open_population, scores, write_csv, write_json
from src.clustering.kmeans_batch import cross_partition_collisions
from src.clustering.phase2_stability import cluster_alignment
from src.clustering.profiles import _profile_frame, booking_profiles
from src.preprocessing.clustering.completion.cohort import read_descriptive_bookings
from src.preprocessing.clustering.feature_contract import BLOCKED
from src.preprocessing.clustering.population import EXCLUSIONS, RAW, ROOT, SOURCES, digest_json, fingerprint
from src.preprocessing.clustering.transformers import BookingPreprocessor


CHOICE = ROOT / "src/clustering/configs/completion_selection.json"
FREEZE = OUTPUT / "freeze.json"
ASSIGNMENTS = OUTPUT / "assignments.csv"
BENCHMARK_FREEZE = ROOT / "outputs/clustering/final/freeze.json"
VISUAL_FIELDS = ("LeadTime", "TotalNights", "TotalGuestsObserved", "TotalOfSpecialRequests")
HISTOGRAMS = {"LeadTime": [0, 7, 30, 90, 180, 365, np.inf], "TotalNights": [0, 1, 2, 3, 5, 8, np.inf],
              "TotalGuestsObserved": [1, 2, 3, 4, 5, np.inf], "TotalOfSpecialRequests": [0, 1, 2, 3, 4, np.inf]}


def freeze():
    if FREEZE.exists():
        return verify_freeze()
    protocol = read_json(OUTPUT / "protocol.json")
    archive = read_json(OUTPUT / "search.json")
    config = read_json(CHOICE)
    if protocol["name"] != PROTOCOL or digest_json(protocol) != archive["study_key"]:
        raise ValueError("Selection requires development metrics under the completion protocol")
    if set(config["optimized"]) != set(BASELINES) or set(BLOCKED).intersection(SOURCES):
        raise ValueError("The selection or source feature contract is invalid")
    models = {}
    source_files = [BENCHMARK_FREEZE, CHOICE, OUTPUT / "protocol.json", OUTPUT / "search.json", Path(__file__),
                    ROOT / "src/preprocessing/clustering/completion/cohort.py"]
    trials = {row["id"]: row for row in archive["runs"]}
    for role, ids in (("baseline", BASELINES), ("optimized", config["optimized"])):
        for algorithm, key in ids.items():
            trial = trials[key]
            if trial["algorithm"] != algorithm or not trial["converged"] or trial["k"] != len(trial["sizes"]):
                raise ValueError(f"Invalid selection: {key}")
            if role == "optimized":
                path = OUTPUT / "stability" / f"{key}.json"
                stability = read_json(path)
                if stability["study_key"] != archive["study_key"] or len(stability["runs"]) != 6:
                    raise ValueError(f"Missing seed and group stability evidence: {key}")
                source_files.append(path)
            models[f"{algorithm}_{role}"] = trial
    protected = {**read_json(BENCHMARK_FREEZE)["selection"]["protected_file_hashes"],
                 EXCLUSIONS: protocol["manifest"]["sources"][EXCLUSIONS]}
    frozen = {"protocol": PROTOCOL, "benchmark": BENCHMARK, "created_utc": datetime.now(timezone.utc).isoformat(),
              "development_protocol": protocol, "selection": config, "models": models, "protected_sources": protected,
              "files": {p.relative_to(ROOT).as_posix(): fingerprint(p) for p in source_files},
              "cohort_policy": {"fit_preprocessing": "benchmark_fit_only", "fit_estimators": "all_eligible_h2_predictors",
                                "eligibility": "positive recorded guest count", "test_metrics": "historical benchmark only"}}
    write_json(FREEZE, frozen)
    return verify_freeze()


def verify_freeze():
    frozen = read_json(FREEZE)
    if frozen["protocol"] != PROTOCOL or frozen["benchmark"] != BENCHMARK:
        raise ValueError("Unexpected clustering completion freeze")
    for name, sha in (frozen["files"] | frozen["protected_sources"]).items():
        if fingerprint(ROOT / name) != sha:
            raise ValueError(f"Frozen input changed: {name}")
    return frozen


def projected_geometry(model, projection):
    if hasattr(model, "cluster_centers_"):
        return {"centers": projection.transform(model.cluster_centers_).tolist(), "covariances": None}
    projected_covariances = []
    for i in range(model.n_components):
        if model.covariance_type == "tied":
            covariance = model.covariances_
        elif model.covariance_type == "diag":
            covariance = np.diag(model.covariances_[i])
        elif model.covariance_type == "spherical":
            covariance = np.eye(model.means_.shape[1]) * model.covariances_[i]
        else:
            covariance = model.covariances_[i]
        projected_covariances.append((projection.components_ @ covariance @ projection.components_.T).tolist())
    return {"centers": projection.transform(model.means_).tolist(), "covariances": projected_covariances}


def distributions(profile, labels):
    result = {}
    for name, bins in HISTOGRAMS.items():
        values = profile[name]
        names = [f"{int(lo)}–{int(hi) - 1}" if np.isfinite(hi) and hi - lo > 1 else str(int(lo)) if np.isfinite(hi)
                 else f"{int(lo)}+" for lo, hi in zip(bins[:-1], bins[1:], strict=True)]
        result[name] = {"bins": names, "population": np.histogram(values.dropna(), bins)[0].tolist(),
                        "clusters": {str(c): np.histogram(values.loc[labels.eq(c)].dropna(), bins)[0].tolist()
                                     for c in sorted(labels.unique())}}
    return result


def descriptive(restore=False):
    frozen = verify_freeze()
    protocol = frozen["development_protocol"]
    population = open_population()
    if population.metadata != protocol["manifest"]:
        raise ValueError("Development population differs from the frozen manifest")
    fit = population.load_development("fit")
    fit_valid = population.load_development("validation") if not restore else None
    raw, excluded = read_descriptive_bookings(ROOT, frozen["protected_sources"][RAW])
    if len(raw) + len(excluded) != population.metadata["raw_rows"] or not fit.index.isin(raw.index).all():
        raise ValueError("Complete cohort failed to reconcile to the original snapshot")
    assignments = pd.DataFrame({"raw_record_number": raw.index.str.rsplit("-", n=1).str[-1].astype(int)}, index=raw.index)
    artifacts = {}
    summaries = {}
    rows = []
    if not restore:
        refs = {k: BookingPreprocessor(v).fit(fit) for k, v in protocol["references"].items()}
        comparison = Comparison(raw, refs, "complete_descriptive_in_sample")
        ref = refs["mixed_reference"]
        common = PCA(n_components=2, svd_solver="full").fit(ref.transform(fit))
        ref_xy = common.transform(ref.transform(raw.loc[comparison.panel]))
        original = _profile_frame(raw)
        write_json(OUTPUT / "projection.json", {"explained_variance": common.explained_variance_ratio_.tolist(),
                                                "common_panel": comparison.panel_metadata})
    ARTIFACTS.mkdir(parents=True, exist_ok=True)
    for name, config in frozen["models"].items():
        spec = protocol["representations"][config["representation"]]
        prep, X_fit, matrix, prep_s = fit_prepared(fit, raw, spec)
        model, elapsed, captured = fit_model(config, matrix)
        tick = perf_counter()
        labels = validated_labels(model, matrix, raw)
        predict_s = perf_counter() - tick
        if labels.nunique() != config["k"]:
            raise ValueError(f"The complete-cohort fit lost a component: {name}")
        pipeline = Pipeline([("preprocess", prep), ("model", model)])
        staged = ARTIFACTS / f"{name}.joblib.tmp"
        path = ARTIFACTS / f"{name}.joblib"
        joblib.dump(pipeline, staged, compress=3)
        loaded = joblib.load(staged)
        np.testing.assert_array_equal(loaded.predict(raw), labels)
        staged.replace(path)
        artifacts[name] = fingerprint(path)
        assignments[name] = labels
        probabilities = None
        uncertainty = None
        cluster_uncertainty = {}
        if config["algorithm"] == "gmm":
            probabilities = pd.DataFrame(model.predict_proba(matrix), index=raw.index)
            np.testing.assert_allclose(loaded.predict_proba(raw), probabilities, atol=1e-10)
            values, uncertainty = membership_uncertainty(probabilities)
            cluster_uncertainty = {str(k): float(values.loc[labels.eq(k), "max_probability"].lt(.8).mean())
                                   for k in labels.unique()}
            if name == "gmm_optimized":
                assignments = assignments.join(values.add_prefix("gmm_")).join(probabilities.add_prefix("gmm_probability_"))
        if restore:
            continue
        dev_model, _, _ = fit_model(config, X_fit)
        Y_valid = prep.transform(fit_valid)
        dev_labels = validated_labels(dev_model, Y_valid, fit_valid)
        aliases = cross_partition_collisions(pd.DataFrame(X_fit), pd.DataFrame(Y_valid))
        matched = cluster_alignment(dev_labels, labels.loc[fit_valid.index])
        metrics = comparison.evaluate(labels)
        metrics["native"] = scores(matrix, labels, raw.index, (comparison.partition, config["representation"]), comparison.panel)
        details = model_details(model, matrix, matrix)
        dest = OUTPUT / "models" / name
        profile = booking_profiles(raw, labels, probabilities)
        write_csv(dest / "profiles.csv", profile)
        write_csv(dest / "validation_profiles.csv", booking_profiles(fit_valid, dev_labels))
        write_json(dest / "features.json", prep.manifest())
        write_json(dest / "distributions.json", distributions(original, labels))
        projection = PCA(n_components=2, svd_solver="full").fit(X_fit)
        panel_xy = projection.transform(prep.transform(raw.loc[comparison.panel]))
        coordinates = original.loc[comparison.panel, list(VISUAL_FIELDS)].assign(
            cluster=labels.loc[comparison.panel], common_x=ref_xy[:, 0], common_y=ref_xy[:, 1],
            model_x=panel_xy[:, 0], model_y=panel_xy[:, 1])
        if probabilities is not None:
            coordinates["max_probability"] = values.loc[comparison.panel, "max_probability"]
        write_csv(dest / "projection.csv", coordinates.rename_axis("booking_id"), index=True)
        geometry = projected_geometry(model, projection)
        centers = model.cluster_centers_ if hasattr(model, "cluster_centers_") else model.means_
        write_csv(dest / "native_centers.csv", pd.DataFrame(centers, columns=prep.get_feature_names_out()).rename_axis("cluster"), index=True)
        sizes = cluster_sizes(labels)
        summaries[name] = {"id": config["id"], "algorithm": config["algorithm"], "rows": len(raw),
                           "fitting_seconds": elapsed, "development_preprocess_and_transform_seconds": prep_s,
                           "prediction_seconds": predict_s, "fit_warnings": captured, "sizes": sizes,
                           "metrics": metrics, "details": details, "uncertainty": uncertainty,
                           "cluster_uncertainty": cluster_uncertainty, "development_encoded_aliases": aliases,
                           "development_to_full_validation_ari": float(adjusted_rand_score(dev_labels, labels.loc[fit_valid.index])),
                           "matched_validation_clusters": matched, "projected_geometry": geometry,
                           "model_projection_explained_variance": projection.explained_variance_ratio_.tolist()}
        for scope, evaluation in (("reused_validation", config["metrics"]), ("complete_descriptive_in_sample", metrics)):
            for space, values in evaluation.items():
                rows.append(dict(model=name, configuration=config["id"], scope=scope, space=space,
                                 rows=len(fit_valid) if scope == "reused_validation" else len(raw),
                                 fit_seconds=config["fit_seconds"] if scope == "reused_validation" else elapsed, **values))
        print(f"{name}: {len(raw):,} eligible bookings; full fit {elapsed:.2f}s", flush=True)
    if restore:
        published = pd.read_csv(ASSIGNMENTS, index_col="booking_id")
        if not published.index.equals(assignments.index) or not published.columns.equals(assignments.columns):
            raise ValueError("Restored assignments differ in coverage or schema")
        np.testing.assert_array_equal(assignments.iloc[:, :5], published.iloc[:, :5])
        np.testing.assert_allclose(assignments.iloc[:, 5:], published.iloc[:, 5:], atol=1e-10)
    else:
        write_csv(ASSIGNMENTS, assignments, index=True)
        write_csv(OUTPUT / "exclusions.csv", excluded)
        write_csv(OUTPUT / "comparison.csv", pd.DataFrame(rows))
        write_json(OUTPUT / "results.json", summaries)
        old_exclusions = pd.read_csv(ROOT / EXCLUSIONS, usecols=["reason", "raw_record_number"])
        old_numbers = set(old_exclusions.raw_record_number)
        new_numbers = set(excluded.raw_record_number)
        write_json(OUTPUT / "coverage.json", {
            "raw_rows": len(raw) + len(excluded), "eligible": len(raw), "excluded": len(excluded),
            "restored_from_inherited_exclusions": sorted(old_numbers - new_numbers),
            "new_exclusions": sorted(new_numbers - old_numbers), "coverage_by_model": {k: v["rows"] for k, v in summaries.items()},
            "allowed_sources": list(SOURCES), "hashes_verified": frozen["protected_sources"],
            "ordered_booking_ids_sha256": digest_json(raw.index.tolist()), "assignments_sha256": fingerprint(ASSIGNMENTS),
            "descriptive_labels_ari": float(adjusted_rand_score(assignments.kmeans_optimized, assignments.gmm_optimized)),
            "preprocessing_fit_rows": len(fit), "freeze_sha256": fingerprint(FREEZE),
        })
    write_json(ARTIFACTS / "manifest.json", {"freeze_sha256": fingerprint(FREEZE), "files": artifacts})
    verify_freeze()
    print(f"Verified {'restored' if restore else 'saved'} artifacts and {len(raw):,} assignments per configuration.")


def load_descriptive_model(algorithm, role="optimized"):
    meta = read_json(ARTIFACTS / "manifest.json")
    name = f"{algorithm}_{role}"
    path = ARTIFACTS / f"{name}.joblib"
    if meta["freeze_sha256"] != fingerprint(FREEZE) or meta["files"][name] != fingerprint(path):
        raise ValueError("Local saved model differs from the completed clustering manifest")
    return joblib.load(path)


def compare_hierarchical(csv, partition):
    from src.clustering.final_cli import align_labels

    frozen = verify_freeze()
    population = open_population()
    fit = population.load_development("fit")
    raw = (population.load_development("validation") if partition == "validation" else
           read_descriptive_bookings(ROOT, frozen["protected_sources"][RAW])[0])
    refs = {k: BookingPreprocessor(v).fit(fit) for k, v in frozen["development_protocol"]["references"].items()}
    evaluation = Comparison(raw, refs, partition)
    labels = align_labels(pd.read_csv(csv), raw.index)
    print(json.dumps({"partition": partition, "rows": len(raw), "panel": evaluation.panel_metadata,
                      "metrics": evaluation.evaluate(labels), "sizes": cluster_sizes(labels)}, indent=2))


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="stage", required=True)
    for stage in ("freeze", "full", "restore"):
        sub.add_parser(stage)
    predict = sub.add_parser("assign")
    predict.add_argument("--algorithm", choices=("kmeans", "gmm"), required=True)
    predict.add_argument("--input", type=Path, required=True)
    predict.add_argument("--role", choices=("optimized", "baseline"), default="optimized")
    other = sub.add_parser("compare-hierarchical")
    other.add_argument("--partition", choices=("validation", "complete_descriptive"), default="validation")
    other.add_argument("--input", type=Path, required=True)
    args = parser.parse_args(argv)
    with threadpool_limits(limits=THREADS):
        if args.stage == "freeze":
            saved = freeze()
            print(f"Frozen {len(saved['models'])} baseline and optimized configurations.")
        elif args.stage in {"full", "restore"}:
            descriptive(restore=args.stage == "restore")
        elif args.stage == "compare-hierarchical":
            compare_hierarchical(args.input, args.partition)
        else:
            model = load_descriptive_model(args.algorithm, args.role)
            raw = pd.read_csv(args.input, usecols=list(model.named_steps["preprocess"].sources_), dtype=str, keep_default_na=False)
            print(assign(model, raw).to_csv(index=False, lineterminator="\n"), end="")


if __name__ == "__main__":
    main()
