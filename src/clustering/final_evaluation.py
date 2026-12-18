"""Freeze and evaluate the selected H2 models on a reserved group holdout."""

import argparse
from datetime import datetime, timezone
import json
from time import perf_counter

import joblib
import numpy as np
import pandas as pd
from sklearn.decomposition import PCA
from sklearn.metrics import adjusted_rand_score, silhouette_samples
from sklearn.pipeline import Pipeline
from threadpoolctl import threadpool_limits

from src.clustering.evaluation import cluster_sizes, membership_uncertainty, validate_probabilities
from src.clustering.final_study import (
    ARTIFACTS, BASELINES, OUTPUT, PROTOCOL, SEED, THREADS, Comparison, Development, eligible,
    fit_model, model_details, open_population, scores, write_csv, write_json,
)
from src.clustering.profiles import booking_profiles, distinctive_characteristics
from src.preprocessing.clustering.feature_contract import CORE_SOURCES, normalize_sources
from src.preprocessing.clustering.population import ROOT, digest_json, fingerprint, panel


SELECTION = ROOT / "src/clustering/configs/final_selection.json"
FREEZE = OUTPUT / "freeze.json"
SUMMARY = OUTPUT / "final_comparison.csv"
COLLISION_PANEL = 3000


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def relative(path):
    return path.relative_to(ROOT).as_posix()


def attest_evaluation():
    return fingerprint(ROOT / "src/clustering/final_evaluation.py")


def verify_freeze(population, *, allow_missing_artifacts=False):
    frozen = read_json(FREEZE)
    if (frozen["protocol"] != PROTOCOL or frozen["population"] != population.metadata
            or frozen["evaluation_source_sha256"] != attest_evaluation()
            or frozen["selection_sha256"] != fingerprint(SELECTION)):
        raise ValueError("The evaluation code, selection or population differs from the recorded freeze")
    for relative_path, expected in frozen["files"].items():
        path = ROOT / relative_path
        if allow_missing_artifacts and path.is_relative_to(ARTIFACTS) and not path.exists():
            continue
        if fingerprint(path) != expected:
            raise ValueError(f"Frozen file changed: {relative_path}")
    return frozen


def freeze():
    study = Development()
    existing = None
    if FREEZE.exists():
        existing = verify_freeze(study.population, allow_missing_artifacts=True)
        if all((ROOT / path).exists() for path in existing["files"]):
            return existing
    selection = read_json(SELECTION)
    if set(selection["optimized"]) != set(BASELINES):
        raise ValueError("Select one optimized configuration per algorithm")
    rows = {r["id"]: r for r in study.records()}
    ARTIFACTS.mkdir(parents=True, exist_ok=True)
    files = dict(study.provenance["files"])

    def save(name, value):
        path = ARTIFACTS / f"{name}.joblib"
        key = relative(path)
        if existing is None or not path.exists():
            staged = path.with_suffix(".joblib.tmp")
            joblib.dump(value, staged, compress=3)
            fitted_hash = fingerprint(staged)
            if existing is not None and existing["files"][key] != fitted_hash:
                staged.unlink()
                raise ValueError(f"Regenerated artifact fingerprint differs for {name}. Use the freeze software versions.")
            staged.replace(path)
        files[key] = fingerprint(path)
        return key

    references = {name: save(f"reference_{name}", prep) for name, prep in study.references.items()}
    primary_fit = study.references["primary"].transform(study.fit)
    pca = PCA(n_components=2, svd_solver="full").fit(primary_fit)
    projection = save("reference_projection", pca)
    models = {}
    for role, ids in (("baseline", BASELINES), ("optimized", selection["optimized"])):
        for algorithm, identifier in ids.items():
            row = rows[identifier]
            if row["status"] != "completed" or row["algorithm"] != algorithm or row["k"] < 2:
                raise ValueError(f"Invalid selected run: {identifier}")
            if role == "optimized":
                stability = OUTPUT / "stability" / f"{identifier}.json"
                stability_record = read_json(stability)
                if stability_record["study_key"] != study.key or not eligible(row):
                    raise ValueError(f"Missing compatible development evidence: {identifier}")
                files[relative(stability)] = fingerprint(stability)
            source = OUTPUT / "runs" / f"{identifier}.json"
            files[relative(source)] = fingerprint(source)
            prep, X, Y, _ = study.prepared(row["representation"])
            model, elapsed, captured = fit_model(row, X)
            pipeline = Pipeline([("preprocess", prep), ("model", model)])
            name = f"{algorithm}_{role}"
            path = save(name, pipeline)
            restored = joblib.load(ROOT / path)
            labels = pd.Series(restored.predict(study.validation), index=study.validation.index)
            np.testing.assert_array_equal(labels, model.predict(Y))
            if algorithm == "gmm":
                np.testing.assert_allclose(restored.predict_proba(study.validation), model.predict_proba(Y))
            reproduced = study.comparison.evaluate(labels)
            for space, metrics in reproduced.items():
                for metric, value in metrics.items():
                    np.testing.assert_allclose(value, row["common"][space][metric], rtol=1e-6, atol=1e-8)
            models[name] = {"id": identifier, "algorithm": algorithm, "role": role, "artifact": path,
                            "parameters": row["parameters"], "representation": row["representation"],
                            "sources": list(prep.sources_), "search_fit_seconds": row["fit_seconds"],
                            "preprocessing_seconds": row["preprocessing_seconds"], "refit_seconds": elapsed,
                            "warnings": captured, "reload_checked_on_validation": True}
            write_json(OUTPUT / "features" / f"{name}.json", prep.manifest())
    frozen = {"protocol": PROTOCOL, "created_utc": datetime.now(timezone.utc).isoformat(),
              "selection": selection, "selection_sha256": fingerprint(SELECTION), "study_key": study.key,
              "population": study.population.metadata, "evaluation_source_sha256": attest_evaluation(),
              "evaluation": {"silhouette_panel": study.comparison.panel_metadata, "test_panel_seed": SEED,
                             "other_metrics_use_all_rows": True, "collision_panel_size": COLLISION_PANEL,
                             "pca_explained_variance": pca.explained_variance_ratio_.tolist()},
              "software": study.provenance["versions"], "files": files, "references": references,
              "projection": projection, "models": models}
    if existing is not None:
        return verify_freeze(study.population)
    write_json(FREEZE, frozen)
    return frozen


def exact_collision_mask(fit, evaluation):
    return pd.MultiIndex.from_arrays(evaluation.T).isin(pd.MultiIndex.from_arrays(fit.T).unique())


def analytical_partitions(population, frozen):
    """Verify the on-disk freeze immediately before releasing eligible held-out fields."""
    if frozen != verify_freeze(population):
        raise ValueError("Freeze authentication failed")
    yield "validation", population.load_development("validation")
    chosen = population.membership.loc[population.membership["partition"].eq("test"), "booking_id"].tolist()
    yield "test", population._load_rows(chosen)


def evaluate_model(name, metadata, pipeline, raw_fit, comparison, pca):
    raw = comparison.raw
    evaluation = comparison.partition
    dest = OUTPUT / evaluation / name
    preprocessor = pipeline.named_steps["preprocess"]
    estimator = pipeline.named_steps["model"]
    X, Y = preprocessor.transform(raw_fit), preprocessor.transform(raw)
    start = perf_counter()
    labels = pd.Series(estimator.predict(Y), index=raw.index, name="cluster")
    inference = perf_counter() - start
    common = comparison.evaluate(labels)
    native = scores(Y, labels, raw.index, (evaluation, f"native:{metadata['representation']}"), comparison.panel)
    sizes = cluster_sizes(labels)
    collisions = exact_collision_mask(X, Y)
    # Exclude exact encoded aliases only for a sensitivity analysis, retaining the original full-cohort scores.
    distinct = labels.loc[~collisions]
    distinct_panel, distinct_meta = panel(distinct.index, COLLISION_PANEL, SEED)
    geometry = comparison.matrices["no_history"].loc[distinct.index]
    sensitivity = scores(geometry, distinct, distinct.index, (evaluation, "no_history_no_native_collision"), distinct_panel)
    detail = model_details(estimator, X, Y)
    assignments = pd.DataFrame({"cluster": labels, "exact_native_fit_collision": collisions})
    responsibilities = None
    if metadata["algorithm"] == "gmm":
        responsibilities = pd.DataFrame(estimator.predict_proba(Y), index=raw.index)
        validate_probabilities(responsibilities, labels)
        uncertainty, summary = membership_uncertainty(responsibilities)
        assignments = assignments.join(uncertainty).join(responsibilities.add_prefix("responsibility_"))
        detail["uncertainty"] = summary
    detail["inference_seconds"] = inference
    write_csv(dest / "assignments.csv", assignments.rename_axis("booking_id"), index=True)
    profiles = booking_profiles(raw, labels, responsibilities)
    write_csv(dest / "profiles.csv", profiles)
    write_csv(dest / "distinguishing_characteristics.csv", distinctive_characteristics(profiles))
    projections = pca.transform(comparison.matrices["primary"].loc[comparison.panel].to_numpy())
    points = assignments.loc[comparison.panel].assign(pc1=projections[:, 0], pc2=projections[:, 1])
    panel_labels = labels.loc[comparison.panel]
    if 1 < panel_labels.nunique() < len(panel_labels):
        points["no_history_silhouette"] = silhouette_samples(comparison.distances["no_history"], panel_labels,
                                                           metric="precomputed")
    write_csv(dest / "panel_projection.csv", points.rename_axis("booking_id"), index=True)
    # Projection markers describe the common reference coordinates of assigned bookings.
    # Native estimator means are saved separately because the representations can differ.
    centers = getattr(estimator, "cluster_centers_", getattr(estimator, "means_", None))
    write_csv(dest / "native_centers.csv", pd.DataFrame(centers, columns=preprocessor.get_feature_names_out())
              .rename_axis("cluster"), index=True)
    summary = {"id": metadata["id"], "rows": len(raw), "panel": comparison.panel_metadata, "sizes": sizes,
               "metrics": dict(common, native=native), "details": detail, "collisions": int(collisions.sum()),
               "sensitivity": {"metrics": sensitivity, "panel": distinct_meta, "rows": len(distinct)},
               "categories": preprocessor.category_diagnostics(raw)}
    write_json(dest / "metrics.json", summary)
    return summary, labels


def evaluate():
    population = open_population()
    frozen = verify_freeze(population)
    artifacts = {name: joblib.load(ROOT / meta["artifact"]) for name, meta in frozen["models"].items()}
    references = {name: joblib.load(ROOT / path) for name, path in frozen["references"].items()}
    pca = joblib.load(ROOT / frozen["projection"])
    raw_fit = population.load_development("fit")
    rows = []
    audit = {"protocol": PROTOCOL, "freeze_sha256": fingerprint(FREEZE), "partition_counts": population.metadata["partition_counts"],
             "group_overlap": int(population.membership.groupby("group_id").partition.nunique().gt(1).sum()),
             "fit_has_missing_children": int(normalize_sources(raw_fit, CORE_SOURCES).Children.isna().sum()),
             "partitions": {}}
    audit["protected_file_hashes"] = {name: {"expected": expected, "actual": fingerprint(ROOT / name)}
                                      for name, expected in frozen["selection"]["protected_file_hashes"].items()}
    if any(item["expected"] != item["actual"] for item in audit["protected_file_hashes"].values()):
        raise ValueError("A protected source fingerprint does not match Phase 0")
    for partition, raw in analytical_partitions(population, frozen):
        comparison = Comparison(raw, references, partition)
        assignments = {}
        for name, pipeline in artifacts.items():
            meta = frozen["models"][name]
            status, assignments[name] = evaluate_model(name, meta, pipeline, raw_fit, comparison, pca)
            for space, values in status["metrics"].items():
                rows.append({"partition": partition, "algorithm": meta["algorithm"], "role": meta["role"],
                             "configuration": meta["id"], "space": space, "rows": len(raw),
                             "silhouette_rows": comparison.panel_metadata["rows"], **values,
                             "fit_seconds": meta["search_fit_seconds"], "preprocessing_seconds": meta["preprocessing_seconds"],
                             "clusters": len(status["sizes"]), "min_share": min(s["share"] for s in status["sizes"]),
                             "mean_log_likelihood": status["details"].get("evaluation_log_likelihood"),
                             "mean_entropy": status["details"].get("mean_entropy")})
        audit["partitions"][partition] = {"panel": comparison.panel_metadata,
                                           "optimized_model_ari": float(adjusted_rand_score(
                                               assignments["kmeans_optimized"], assignments["gmm_optimized"]))}
        print(f"Evaluated {partition} on {len(raw):,} bookings", flush=True)
    write_csv(SUMMARY, pd.DataFrame(rows))
    write_json(OUTPUT / "evaluation_audit.json", audit)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("freeze", "evaluate"))
    args = parser.parse_args(argv)
    with threadpool_limits(limits=THREADS):
        if args.stage == "freeze":
            frozen = freeze()
            print(f"Frozen {len(frozen['models'])} fitted pipelines", flush=True)
        else:
            evaluate()


if __name__ == "__main__":
    main()
