"""Train baseline/tuned cancellation trees using the existing classification protocol."""

import argparse
import hashlib
from importlib.metadata import version
from pathlib import Path
import sys
from time import perf_counter

import joblib
import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.model_selection import GridSearchCV, ParameterGrid
from sklearn.pipeline import Pipeline
from sklearn.tree import DecisionTreeClassifier

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.classification import experiment_utils as evaluation
from src.classification.model_pipelines import BookingCleanup, SEED
from src.preprocessing.classification.preprocessing import (
    EXCLUDED_PREDICTORS, PREDICTOR_COLUMNS, build_preprocessor,
)

PARAM_GRID = {
    "model__max_depth": [5, 10, 20, None],
    "model__min_samples_leaf": [1, 5, 20],
    "model__class_weight": [None, "balanced"],
}
QUICK_GRID = {
    "model__max_depth": [5, 10],
    "model__min_samples_leaf": [5],
    "model__class_weight": [None],
}
OUTPUT = evaluation.outdir(False, "decision_tree")
ARTIFACTS = evaluation.artifact_dir(False)


def build_tree_pipeline():
    """Same cleanup and encoding as RF; trees need neither scaling nor PCA."""
    return Pipeline([
        ("cleanup", BookingCleanup()),
        ("preprocessor", build_preprocessor()),
        ("model", DecisionTreeClassifier(random_state=SEED)),
    ])


def validate_folds(X, y, cv, fold_numbers):
    """Check supplied historical folds without constructing a new evaluation split."""
    if list(X.columns) != PREDICTOR_COLUMNS:
        raise ValueError("Expected the agreed 23 classification predictors in their recorded order")
    y, fold_numbers = np.asarray(y), np.asarray(fold_numbers)
    if y.shape != (len(X),) or fold_numbers.shape != (len(X),) or set(y) != {0, 1}:
        raise ValueError("Aligned binary labels and fold numbers are required")
    groups = X.groupby(PREDICTOR_COLUMNS, sort=False, dropna=False).ngroup().to_numpy()
    seen = np.zeros(len(X), dtype=int)
    all_positions = np.arange(len(X))
    for number, (training, validation) in enumerate(cv):
        training, validation = np.asarray(training), np.asarray(validation)
        for positions in (training, validation):
            if (positions.ndim != 1 or not np.issubdtype(positions.dtype, np.integer)
                    or not len(positions) or len(np.unique(positions)) != len(positions)
                    or (positions < 0).any() or (positions >= len(X)).any()):
                raise ValueError("Invalid or repeated CV row positions")
        if (not np.array_equal(np.sort(training), np.setdiff1d(all_positions, validation))
                or not np.all(fold_numbers[validation] == number)):
            raise ValueError("Training/validation rows disagree with recorded fold assignments")
        if np.intersect1d(groups[training], groups[validation]).size:
            raise ValueError("Matching cleaned predictors cross training and validation folds")
        if len(np.unique(y[training])) != 2 or len(np.unique(y[validation])) != 2:
            raise ValueError("Both classes are required in every training and validation fold")
        seen[validation] += 1
    if len(cv) != 5 or not np.all(seen == 1):
        raise ValueError("Exactly five folds and one validation prediction per row are required")
    return groups


def file_hash(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def source_hashes():
    paths = [Path(__file__), ROOT / "src/classification/model_pipelines.py",
             ROOT / "src/classification/experiment_utils.py",
             ROOT / "src/preprocessing/classification/preprocessing.py",
             ROOT / "src/preprocessing/shared.py"]
    return {p.relative_to(ROOT).as_posix(): file_hash(p) for p in paths}


def verify_raw_inference(artifact, X):
    """Check ordinary predictor fields, aliases, missing values and new categories."""
    fitted = joblib.load(artifact)
    selected = set(range(min(20, len(X))))
    selected.update(np.flatnonzero(X.Children.isna()).tolist())
    for country in ("CHN", "TLS", "Unknown"):
        positions = np.flatnonzero(X.Country.eq(country))
        if len(positions):
            selected.add(int(positions[0]))
    canonical = X.iloc[sorted(selected)].copy()
    raw = canonical.astype(object).copy()
    for column in raw:
        raw[column] = raw[column].map(lambda value: None if pd.isna(value) else f" {value} ")
    raw["Country"] = raw["Country"].replace({" CHN ": " CN ", " TLS ": " TMP ", " Unknown ": " NULL "})
    for column in ("Agent", "Company"):
        raw[column] = raw[column].replace({" NotApplicable ": " NULL "})
    raw.loc[canonical.Children.isna(), "Children"] = " NA "
    np.testing.assert_allclose(fitted.predict_proba(raw), fitted.predict_proba(canonical), rtol=0, atol=1e-12)
    np.testing.assert_array_equal(fitted.predict(raw), fitted.predict(canonical))
    new_values = raw.iloc[:2].copy()
    new_values["Agent"], new_values["Company"] = "NEW_AGENT_FOR_INFERENCE", "NEW_COMPANY_FOR_INFERENCE"
    new_values["Country"], new_values["Children"] = "NA", None
    probabilities = fitted.predict_proba(new_values)
    if not np.isfinite(probabilities).all():
        raise RuntimeError("Non-finite probabilities for missing/new booking values")
    np.testing.assert_allclose(probabilities.sum(axis=1), 1)
    return {"checked_rows": len(raw), "raw_and_canonical_predictions_match": True,
            "missing_children_and_unseen_categories_pass": True,
            "predictor_only_fields": list(raw.columns), "artifact_sha256": file_hash(artifact)}


def save_tree_reports(results, fitted, output):
    """Use existing classification charts plus tree-specific comparison/explanation."""
    import matplotlib.pyplot as plt
    from sklearn.tree import plot_tree

    labels, positions = results.status.tolist(), np.arange(len(results))
    fig, ax = plt.subplots(figsize=(7, 4), layout="constrained")
    ax.bar(positions - .18, results.train_f1_mean, width=.36, label="Training")
    ax.bar(positions + .18, results.val_f1_mean, width=.36,
           yerr=results.val_f1_std, capsize=5, label="Validation")
    ax.set(xticks=positions, xticklabels=labels, ylim=(0, 1.05),
           ylabel="Cancellation-class F1 (higher is better)",
           title="Five-fold means; validation error bars show fold standard deviation")
    ax.legend()
    fig.savefig(output / "baseline_vs_tuned.png", dpi=160)
    plt.close(fig)
    fig, ax = plt.subplots(figsize=(20, 9), layout="constrained")
    plot_tree(fitted.named_steps["model"], max_depth=2,
              feature_names=fitted.named_steps["preprocessor"].get_feature_names_out(),
              class_names=["Not canceled (0)", "Canceled (1)"],
              filled=True, rounded=True, fontsize=8, ax=ax)
    ax.set_title("Tuned tree: first levels. Numeric thresholds use original units; categories use 0/1 indicators.")
    fig.savefig(output / "tree_first_levels.png", dpi=160)
    plt.close(fig)


def run_experiment(X, y, cv, fold_numbers, output_dir=OUTPUT, artifact_dir=ARTIFACTS,
                   *, param_grid=None, n_jobs=2):
    """Evaluate one model family; final holdout selection/evaluation is separate."""
    start = perf_counter()
    # clean the predictors, verify the existing five folds, recoords experiment settings and file fingerprints, and builds the tree pipeline.
    X = BookingCleanup().fit_transform(X)  # Fixed rules only; no learned statistics.
    y, fold_numbers = np.asarray(y), np.asarray(fold_numbers)
    groups = validate_folds(X, y, cv, fold_numbers)
    grid = PARAM_GRID if param_grid is None else param_grid
    output, artifacts = Path(output_dir), Path(artifact_dir)
    output.mkdir(parents=True, exist_ok=True)
    artifacts.mkdir(parents=True, exist_ok=True)
    manifest = {
        "status": "running", "target": "IsCanceled", "positive_class": 1,
        "training_rows": len(X), "class_counts": {str(k): int((y == k).sum()) for k in (0, 1)},
        "predictors": PREDICTOR_COLUMNS, "excluded_predictors": EXCLUDED_PREDICTORS,
        "prediction_point": "booking_creation_oriented_proxy; source snapshot timing is not fully verified",
        "folds": 5, "predictor_groups": len(np.unique(groups)),
        "cv": "Existing stratified grouped classification folds, replayed without resplitting",
        "selection_metric": "highest mean cancellation-class F1", "fold_std_ddof": 0,
        "decision_rule": "estimator.predict; no threshold tuning; exact binary probability ties select class 0",
        "test_data_used": False, "search_grid": grid,
        "tuning_candidates": len(ParameterGrid(grid)), "parallel_search_workers": n_jobs, "seed": SEED,
        "packages": {name: version(name) for name in ("numpy", "pandas", "scikit-learn", "joblib", "matplotlib")},
        "requirements_sha256": file_hash(ROOT / "requirements.txt"),
        "source_sha256": source_hashes(),
        "data_sha256": file_hash(evaluation.DATA) if evaluation.DATA.exists() else None,
        "historical_fold_sha256": file_hash(evaluation.OLD / "cv_fold_assignments.csv")
            if (evaluation.OLD / "cv_fold_assignments.csv").exists() else None,
        "interpretation": "Tuned CV/OOF reuse selection folds, not nested CV or independent final test estimates.",
    }
    evaluation.json_write(output / "run_manifest.json", manifest)
    pd.DataFrame({"row_index": np.arange(len(X)), "shared_train_record_number": np.arange(len(X)) + 1,
                  "predictor_group": groups, "fold": fold_numbers}).to_csv(output / "fold_assignments.csv", index=False)
    print(f"Classification training rows: {len(X):,}; folds: 5; test set is not used.", flush=True)
    pipeline = build_tree_pipeline()
    # Evaluate the baseline pipeline with default hyperparameters: Train and validate, calculate metrics, fit the baseline on all development data.
    baseline = evaluation.evaluate_cv(
        pipeline, X, y, cv, fold_numbers, output / "baseline", artifacts / "dt_baseline.joblib",
        "Decision Tree baseline", "decision_tree", "original", "baseline")

    # Tune hyperparameters using GridSearchCV with F1 scoring, and evaluate the best model. Save results, configurations, and reports.
    print(f"Tuning {len(ParameterGrid(grid))} settings using cancellation-class F1.", flush=True)
    search = GridSearchCV(pipeline, grid, scoring="f1", cv=cv, n_jobs=n_jobs,
                          refit=False, return_train_score=True, error_score="raise", verbose=2)
    search_start = perf_counter()
    search.fit(X, y)
    search_seconds = perf_counter() - search_start
    tuned_folder = output / "tuned"
    tuned_folder.mkdir(parents=True, exist_ok=True)
    candidates = pd.DataFrame(search.cv_results_).sort_values("rank_test_score")
    candidates["train_validation_f1_gap"] = candidates.mean_train_score - candidates.mean_test_score
    candidates.to_csv(tuned_folder / "search_results.csv", index=False)
    search_meta = {"method": "grid", "scoring": "f1 (positive class 1)", "search_space": grid,
                   "candidates": len(candidates), "folds": 5, "best_params": search.best_params_,
                   "best_cv_f1": float(search.best_score_), "search_seconds": search_seconds, "seed": SEED}
    evaluation.json_write(tuned_folder / "search_summary.json", search_meta)
    best = clone(pipeline).set_params(**search.best_params_)
    #Creates a fresh pipeline with the winning parameters and calls evaluate_cv() again to produce detailed results and save dt_tuned.joblib
    tuned = evaluation.evaluate_cv(
        best, X, y, cv, fold_numbers, tuned_folder, artifacts / "dt_tuned.joblib",
        "Decision Tree tuned", "decision_tree", "original", "tuned", search_meta)
    if not np.isclose(tuned["val_f1_mean"], search.best_score_, rtol=0, atol=1e-12):
        raise RuntimeError("Selected-configuration evaluation disagrees with the tuning score")

    # Checks that both saved pipelines handle raw booking inputs correctly.
    # Saves the best parameters, metrics, inference checks and figures.
    # Verifies that the relevant source code has not changed during training.
    results = pd.DataFrame([baseline, tuned])
    results.to_csv(output / "results.csv", index=False)
    checks, configurations = {}, {}
    for status in ("baseline", "tuned"):
        path = artifacts / f"dt_{status}.joblib"
        checks[status] = verify_raw_inference(path, X)
        fitted = joblib.load(path)
        tree = fitted.named_steps["model"]
        configurations[status] = {"model_parameters": tree.get_params(),
                                  "fitted_depth": int(tree.get_depth()), "fitted_leaves": int(tree.get_n_leaves())}
        row = results.loc[results.status.eq(status)].iloc[0]
        pd.DataFrame([[int(row.oof_tn), int(row.oof_fp)], [int(row.oof_fn), int(row.oof_tp)]],
                     index=["actual_not_canceled_0", "actual_canceled_1"],
                     columns=["predicted_not_canceled_0", "predicted_canceled_1"]).to_csv(output / status / "confusion_matrix.csv")
    evaluation.json_write(output / "best_parameters.json", {"selected_grid_parameters": search.best_params_, **configurations})
    evaluation.json_write(output / "inference_checks.json", checks)
    save_tree_reports(results, joblib.load(artifacts / "dt_tuned.joblib"), output)
    if source_hashes() != manifest["source_sha256"]:
        raise RuntimeError("Source code changed during training; do not treat this run as verified")
    manifest.update(status="complete", inference_checks=checks, selected_grid_parameters=search.best_params_,
                    selection_cv_f1=float(search.best_score_), total_seconds=perf_counter() - start)
    evaluation.json_write(output / "run_manifest.json", manifest)
    columns = ["status", "val_accuracy_mean", "val_precision_mean", "val_recall_mean", "val_f1_mean", "val_f1_std", "val_roc_auc_mean", "val_average_precision_mean"]
    print(results[columns].to_string(index=False), flush=True)
    print(f"Reports: {output}\nPipelines: {artifacts}\nReserved test set was not opened.", flush=True)
    # Returns: A DataFrame containing the baseline and tuned evaluation results.
    return results


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--quick", action="store_true", help="Two settings, same five folds; separate smoke-test outputs")
    parser.add_argument("--jobs", type=int, default=2, help="Parallel search workers; default 2; use 1 for lower memory usage")
    args = parser.parse_args()
    if args.jobs == 0 or args.jobs < -1:
        parser.error("--jobs must be -1 or a positive integer")
    X, y, cv, folds = evaluation.load_development()
    run_experiment(X, y, cv, folds, evaluation.outdir(args.quick, "decision_tree"),
                   evaluation.artifact_dir(args.quick),
                   param_grid=QUICK_GRID if args.quick else PARAM_GRID, n_jobs=args.jobs)


if __name__ == "__main__":
    main()
