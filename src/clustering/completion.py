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
from src.clustering.common import (
    BASELINES, Comparison, assign, cluster_alignment, cross_partition_collisions, fit_model,
    model_details, open_population, read_json, scores, write_csv, write_json,
)
from src.clustering.profiles import _profile_frame, booking_profiles
from src.preprocessing.clustering.completion.cohort import read_descriptive_bookings
from src.preprocessing.clustering.feature_contract import BLOCKED
from src.preprocessing.clustering.population import EXCLUSIONS, RAW, ROOT, SOURCES, digest_json, fingerprint
from src.preprocessing.clustering.transformers import BookingPreprocessor


CHOICE = ROOT / "src/clustering/configs/completion_selection.json"
FREEZE = OUTPUT / "freeze.json"
ASSIGNMENTS = OUTPUT / "assignments.csv"
BENCHMARK_FREEZE = ROOT / "outputs/clustering/review_benchmark/freeze.json"
VISUAL_FIELDS = ("LeadTime", "TotalNights", "TotalGuestsObserved", "TotalOfSpecialRequests")
HISTOGRAMS = {"LeadTime": [0, 7, 30, 90, 180, 365, np.inf], "TotalNights": [0, 1, 2, 3, 5, 8, np.inf],
              "TotalGuestsObserved": [1, 2, 3, 4, 5, np.inf], "TotalOfSpecialRequests": [0, 1, 2, 3, 4, np.inf]}


def freeze():
    # Lock the chosen models' settings + evidence file hashes into freeze.json (done once).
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
    # Record the data-defining evidence files. Source code is not hash-locked:
    # `python -m src.clustering.completion restore` proves the code still
    # reproduces every published assignment instead.
    source_files = [BENCHMARK_FREEZE, CHOICE, OUTPUT / "protocol.json", OUTPUT / "search.json"]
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
    """Check that the data and the files that define the frozen models are unchanged.

    The freeze also records the hashes of the Python code used at freeze time,
    for reference only. Those are deliberately not enforced, so code can be
    cleaned up or commented freely; run `restore` to prove results are unchanged.
    """
    frozen = read_json(FREEZE)
    if frozen["protocol"] != PROTOCOL or frozen["benchmark"] != BENCHMARK:
        raise ValueError("Unexpected clustering completion freeze")
    checked = {name: sha for name, sha in frozen["files"].items() if not name.endswith(".py")}
    for name, sha in (checked | frozen["protected_sources"]).items():
        if fingerprint(ROOT / name) != sha:
            raise ValueError(f"Frozen input changed: {name}")
    return frozen


def projected_geometry(model, projection):
    # Centres (and GMM spreads) projected onto the 2-D PCA view, for the plots.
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
    # Histogram counts per cluster (lead time, nights, guests, requests) for the plots/GUI.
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
    """Fit every frozen configuration on all eligible H2 bookings and save the pipelines.

    The four frozen configurations are the K-Means and GMM baselines and optimized models.

    1. Load the populations: fitting rows (44,329), validation rows (9,499) and the
       full eligible cohort (79,163).
    2. For each model: fit preprocessing on the fitting rows only, fit the clustering
       estimator on the full cohort, save the pipeline and check the saved copy.
    3. restore=True: compare every label and GMM probability with the published CSV.
       restore=False ("full" stage): also write profiles, projections, metrics and the CSV.
    """
    frozen = verify_freeze()
    protocol = frozen["development_protocol"]
    fit_bookings, validation_bookings, cohort, excluded = load_populations(frozen, restore)

    assignments = pd.DataFrame({"raw_record_number": cohort.index.str.rsplit("-", n=1).str[-1].astype(int)},
                               index=cohort.index)
    saved_files, summaries, comparison_rows = {}, {}, []
    views = None if restore else shared_views(protocol, fit_bookings, cohort)
    ARTIFACTS.mkdir(parents=True, exist_ok=True)

    for name, config in frozen["models"].items():
        final = fit_final_pipeline(name, config, protocol, fit_bookings, cohort)
        saved_files[name] = final["sha256"]
        assignments[name] = final["labels"]
        if name == "gmm_optimized":
            assignments = (assignments.join(final["membership"].add_prefix("gmm_"))
                           .join(final["probabilities"].add_prefix("gmm_probability_")))
        if restore:
            continue
        summaries[name], rows = describe_model(name, config, final, fit_bookings, validation_bookings, cohort, views)
        comparison_rows.extend(rows)
        print(f"{name}: {len(cohort):,} eligible bookings; full fit {final['fit_seconds']:.2f}s", flush=True)

    if restore:
        check_against_published(assignments)
    else:
        write_cohort_outputs(frozen, assignments, excluded, comparison_rows, summaries, cohort, fit_bookings)
    write_json(ARTIFACTS / "manifest.json", {"freeze_sha256": fingerprint(FREEZE), "files": saved_files})
    verify_freeze()
    print(f"Verified {'restored' if restore else 'saved'} artifacts and {len(cohort):,} assignments per configuration.")


def load_populations(frozen, restore):
    """Return fitting rows, validation rows (None when restoring), the full cohort and its exclusions."""
    population = open_population()
    if population.metadata != frozen["development_protocol"]["manifest"]:
        raise ValueError("Development population differs from the frozen manifest")
    fit_bookings = population.load_development("fit")
    validation_bookings = None if restore else population.load_development("validation")
    cohort, excluded = read_descriptive_bookings(ROOT, frozen["protected_sources"][RAW])
    if len(cohort) + len(excluded) != population.metadata["raw_rows"] or not fit_bookings.index.isin(cohort.index).all():
        raise ValueError("Complete cohort failed to reconcile to the original snapshot")
    return fit_bookings, validation_bookings, cohort, excluded


def shared_views(protocol, fit_bookings, cohort):
    """Prepare what all models are compared in: the common reference spaces and one shared 2-D PCA view."""
    references = {name: BookingPreprocessor(spec).fit(fit_bookings) for name, spec in protocol["references"].items()}
    comparison = Comparison(cohort, references, "complete_descriptive_in_sample")
    mixed = references["mixed_reference"]
    common_pca = PCA(n_components=2, svd_solver="full").fit(mixed.transform(fit_bookings))
    common_xy = common_pca.transform(mixed.transform(cohort.loc[comparison.panel]))
    write_json(OUTPUT / "projection.json", {"explained_variance": common_pca.explained_variance_ratio_.tolist(),
                                            "common_panel": comparison.panel_metadata})
    return {"comparison": comparison, "common_xy": common_xy, "original_units": _profile_frame(cohort)}


def fit_final_pipeline(name, config, protocol, fit_bookings, cohort):
    """Fit one frozen configuration on the full cohort, save it and confirm the saved copy predicts identically."""
    feature_spec = protocol["representations"][config["representation"]]
    preprocessor, fit_matrix, cohort_matrix, preprocess_seconds = fit_prepared(fit_bookings, cohort, feature_spec)
    model, fit_seconds, warnings = fit_model(config, cohort_matrix)
    tick = perf_counter()
    labels = validated_labels(model, cohort_matrix, cohort)
    predict_seconds = perf_counter() - tick
    if labels.nunique() != config["k"]:
        raise ValueError(f"The complete-cohort fit lost a component: {name}")

    # Save to a temporary file, reload it, and only keep it if it reproduces the labels.
    pipeline = Pipeline([("preprocess", preprocessor), ("model", model)])
    staged, path = ARTIFACTS / f"{name}.joblib.tmp", ARTIFACTS / f"{name}.joblib"
    joblib.dump(pipeline, staged, compress=3)
    loaded = joblib.load(staged)
    np.testing.assert_array_equal(loaded.predict(cohort), labels)
    staged.replace(path)

    final = dict(preprocessor=preprocessor, model=model, fit_matrix=fit_matrix, cohort_matrix=cohort_matrix,
                 labels=labels, fit_seconds=fit_seconds, preprocess_seconds=preprocess_seconds,
                 predict_seconds=predict_seconds, warnings=warnings, sha256=fingerprint(path),
                 probabilities=None, membership=None, uncertainty=None, cluster_uncertainty={})
    if config["algorithm"] == "gmm":
        # Soft assignments: one probability per component, plus how uncertain each booking is.
        probabilities = pd.DataFrame(model.predict_proba(cohort_matrix), index=cohort.index)
        np.testing.assert_allclose(loaded.predict_proba(cohort), probabilities, atol=1e-10)
        membership, uncertainty = membership_uncertainty(probabilities)
        final.update(probabilities=probabilities, membership=membership, uncertainty=uncertainty,
                     cluster_uncertainty={str(k): float(membership.loc[labels.eq(k), "max_probability"].lt(.8).mean())
                                          for k in labels.unique()})
    return final


def describe_model(name, config, final, fit_bookings, validation_bookings, cohort, views):
    """Write one model's profiles, projections and centers; return its summary and comparison rows."""
    comparison, original_units = views["comparison"], views["original_units"]
    preprocessor, model, labels = final["preprocessor"], final["model"], final["labels"]
    fit_matrix, cohort_matrix, probabilities = final["fit_matrix"], final["cohort_matrix"], final["probabilities"]

    # Refit the same configuration on the fitting rows only, to check the full-cohort
    # model keeps the same groups on the validation rows.
    development_model, _, _ = fit_model(config, fit_matrix)
    validation_matrix = preprocessor.transform(validation_bookings)
    development_labels = validated_labels(development_model, validation_matrix, validation_bookings)
    aliases = cross_partition_collisions(pd.DataFrame(fit_matrix), pd.DataFrame(validation_matrix))
    matched = cluster_alignment(development_labels, labels.loc[validation_bookings.index])

    metrics = comparison.evaluate(labels)
    metrics["native"] = scores(cohort_matrix, labels, cohort.index, (comparison.partition, config["representation"]),
                               comparison.panel)
    details = model_details(model, cohort_matrix, cohort_matrix)

    folder = OUTPUT / "models" / name
    write_csv(folder / "profiles.csv", booking_profiles(cohort, labels, probabilities))
    write_csv(folder / "validation_profiles.csv", booking_profiles(validation_bookings, development_labels))
    write_json(folder / "features.json", preprocessor.manifest())
    write_json(folder / "distributions.json", distributions(original_units, labels))

    # 2-D views of the 3,000-booking panel: the model's own PCA and the shared common PCA.
    projection = PCA(n_components=2, svd_solver="full").fit(fit_matrix)
    panel_xy = projection.transform(preprocessor.transform(cohort.loc[comparison.panel]))
    common_xy = views["common_xy"]
    coordinates = original_units.loc[comparison.panel, list(VISUAL_FIELDS)].assign(
        cluster=labels.loc[comparison.panel], common_x=common_xy[:, 0], common_y=common_xy[:, 1],
        model_x=panel_xy[:, 0], model_y=panel_xy[:, 1])
    if probabilities is not None:
        coordinates["max_probability"] = final["membership"].loc[comparison.panel, "max_probability"]
    write_csv(folder / "projection.csv", coordinates.rename_axis("booking_id"), index=True)
    centers = model.cluster_centers_ if hasattr(model, "cluster_centers_") else model.means_
    write_csv(folder / "native_centers.csv",
              pd.DataFrame(centers, columns=preprocessor.get_feature_names_out()).rename_axis("cluster"), index=True)

    summary = {"id": config["id"], "algorithm": config["algorithm"], "rows": len(cohort),
               "fitting_seconds": final["fit_seconds"],
               "development_preprocess_and_transform_seconds": final["preprocess_seconds"],
               "prediction_seconds": final["predict_seconds"], "fit_warnings": final["warnings"],
               "sizes": cluster_sizes(labels), "metrics": metrics, "details": details,
               "uncertainty": final["uncertainty"], "cluster_uncertainty": final["cluster_uncertainty"],
               "development_encoded_aliases": aliases,
               "development_to_full_validation_ari": float(adjusted_rand_score(
                   development_labels, labels.loc[validation_bookings.index])),
               "matched_validation_clusters": matched, "projected_geometry": projected_geometry(model, projection),
               "model_projection_explained_variance": projection.explained_variance_ratio_.tolist()}

    # One row per (scope, space): the recorded validation scores and the new full-cohort scores.
    rows = []
    for scope, evaluation in (("reused_validation", config["metrics"]), ("complete_descriptive_in_sample", metrics)):
        validation_scope = scope == "reused_validation"
        for space, values in evaluation.items():
            rows.append(dict(model=name, configuration=config["id"], scope=scope, space=space,
                             rows=len(validation_bookings) if validation_scope else len(cohort),
                             fit_seconds=config["fit_seconds"] if validation_scope else final["fit_seconds"],
                             **values))
    return summary, rows


def check_against_published(assignments):
    """Fail unless every restored label and GMM probability matches the published assignment CSV."""
    published = pd.read_csv(ASSIGNMENTS, index_col="booking_id")
    if not published.index.equals(assignments.index) or not published.columns.equals(assignments.columns):
        raise ValueError("Restored assignments differ in coverage or schema")
    np.testing.assert_array_equal(assignments.iloc[:, :5], published.iloc[:, :5])       # record number + 4 label columns
    np.testing.assert_allclose(assignments.iloc[:, 5:], published.iloc[:, 5:], atol=1e-10)  # GMM probability columns


def write_cohort_outputs(frozen, assignments, excluded, comparison_rows, summaries, cohort, fit_bookings):
    """Write the assignment CSV, the comparison table, per-model results and the coverage audit."""
    write_csv(ASSIGNMENTS, assignments, index=True)
    write_csv(OUTPUT / "exclusions.csv", excluded)
    write_csv(OUTPUT / "comparison.csv", pd.DataFrame(comparison_rows))
    write_json(OUTPUT / "results.json", summaries)
    old_numbers = set(pd.read_csv(ROOT / EXCLUSIONS, usecols=["reason", "raw_record_number"]).raw_record_number)
    new_numbers = set(excluded.raw_record_number)
    write_json(OUTPUT / "coverage.json", {
        "raw_rows": len(cohort) + len(excluded), "eligible": len(cohort), "excluded": len(excluded),
        "restored_from_inherited_exclusions": sorted(old_numbers - new_numbers),
        "new_exclusions": sorted(new_numbers - old_numbers),
        "coverage_by_model": {name: summary["rows"] for name, summary in summaries.items()},
        "allowed_sources": list(SOURCES), "hashes_verified": frozen["protected_sources"],
        "ordered_booking_ids_sha256": digest_json(cohort.index.tolist()), "assignments_sha256": fingerprint(ASSIGNMENTS),
        "descriptive_labels_ari": float(adjusted_rand_score(assignments.kmeans_optimized, assignments.gmm_optimized)),
        "preprocessing_fit_rows": len(fit_bookings), "freeze_sha256": fingerprint(FREEZE),
    })


def load_descriptive_model(algorithm, role="optimized"):
    # Load a saved pipeline (.joblib) after checking it matches the freeze.
    meta = read_json(ARTIFACTS / "manifest.json")
    name = f"{algorithm}_{role}"
    path = ARTIFACTS / f"{name}.joblib"
    if meta["freeze_sha256"] != fingerprint(FREEZE) or meta["files"][name] != fingerprint(path):
        raise ValueError("Local saved model differs from the completed clustering manifest")
    return joblib.load(path)


def compare_hierarchical(csv, partition):
    # Score a teammate's labels CSV in the same shared views as our models.
    from src.clustering.common import align_labels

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
    # Command line: freeze | full | restore | assign | compare-hierarchical.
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
