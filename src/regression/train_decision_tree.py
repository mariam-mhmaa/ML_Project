"""Baseline and tuned ADR Decision Trees; the reserved test set stays untouched."""

import argparse
import hashlib
from importlib.metadata import version
import json
from pathlib import Path
import sys
from time import perf_counter

import joblib
import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import GridSearchCV, GroupKFold, ParameterGrid
from sklearn.tree import DecisionTreeRegressor

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.preprocessing.regression.preprocessing import (
    EXCLUDED_PREDICTORS,
    PREDICTOR_COLUMNS,
    RANDOM_STATE,
    TARGET_COLUMN,
    TRAIN_INPUT,
    build_modeling_pipeline,
    load_training_frame,
    prepare_training_frame,
)

OUTPUT = PROJECT_ROOT / "outputs/regression/decision_tree"
ARTIFACTS = PROJECT_ROOT / "artifacts/regression"
SCORING = {
    "mae": "neg_mean_absolute_error",
    "mse": "neg_mean_squared_error",
    "rmse": "neg_root_mean_squared_error",
    "r2": "r2",
}
PARAM_GRID = {
    "model__max_depth": [5, 10, 20, None],
    "model__min_samples_leaf": [1, 5, 20],
    "model__min_samples_split": [2, 10],
}


def metric_values(actual, predicted):
    """Errors are positive here; lower is better except for R-squared."""
    mse = mean_squared_error(actual, predicted)
    return {
        "mae": float(mean_absolute_error(actual, predicted)),
        "mse": float(mse),
        "rmse": float(np.sqrt(mse)),
        "r2": float(r2_score(actual, predicted)),
    }


def make_folds(X, y, n_splits=5):
    """Use the same input-based groups and reproducible folds as other regressors."""
    groups = X.groupby(PREDICTOR_COLUMNS, dropna=False, sort=False).ngroup().to_numpy()
    splitter = GroupKFold(n_splits=n_splits, shuffle=True, random_state=RANDOM_STATE)
    folds = list(splitter.split(X, y, groups))
    fold_numbers = np.zeros(len(X), dtype=int)
    for number, (training, validation) in enumerate(folds, start=1):
        if np.intersect1d(groups[training], groups[validation]).size:
            raise RuntimeError("Matching predictor groups crossed a validation boundary")
        fold_numbers[validation] += 1
    if not np.all(fold_numbers == 1):
        raise RuntimeError("Each training row must have exactly one validation prediction")
    return groups, folds


def evaluate_folds(pipeline, X, y, folds, status):
    """Diagnostic predictions reuse selection folds; this is not nested validation."""
    rows, predictions = [], []
    for number, (training, validation) in enumerate(folds, start=1):
        fitted = clone(pipeline)
        start = perf_counter()
        fitted.fit(X.iloc[training], y.iloc[training])
        seconds = perf_counter() - start
        for split, positions in (("training", training), ("validation", validation)):
            predicted = fitted.predict(X.iloc[positions])
            rows.append({
                "status": status, "fold": number, "split": split,
                "rows": len(positions), "fit_seconds": seconds,
                **metric_values(y.iloc[positions], predicted),
            })
            if split == "validation":
                predictions.append(pd.DataFrame({
                    "status": status,
                    "shared_train_record_number": X.index.to_numpy()[positions] + 1,
                    "fold": number,
                    "actual_adr": y.iloc[positions].to_numpy(),
                    "predicted_adr": predicted,
                    "residual_actual_minus_predicted": y.iloc[positions].to_numpy() - predicted,
                }))
    return pd.DataFrame(rows), pd.concat(predictions, ignore_index=True)


def save_figures(results, predictions, fitted, destination):
    """Pictures use validation predictions and the fitted tuned tree's first levels."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from sklearn.tree import plot_tree

    destination.mkdir(parents=True, exist_ok=True)
    fig, ax = plt.subplots(figsize=(7, 4), layout="constrained")
    ax.bar(results["status"], results["rmse"], yerr=results["rmse_std"], capsize=6)
    ax.set(ylabel="ADR RMSE (lower is better)", title="Mean validation RMSE +/- fold standard deviation")
    fig.savefig(destination / "baseline_vs_tuned.png", dpi=160)
    plt.close(fig)

    tuned = predictions.loc[predictions["status"].eq("tuned")]
    fig, axes = plt.subplots(1, 2, figsize=(11, 4), layout="constrained")
    axes[0].hexbin(tuned.actual_adr, tuned.predicted_adr, gridsize=50, mincnt=1, bins="log")
    limit = max(tuned.actual_adr.max(), tuned.predicted_adr.max())
    axes[0].plot([0, limit], [0, limit], color="red", linestyle="--")
    axes[0].set(xlabel="Actual ADR", ylabel="Predicted ADR", title="Selection-fold validation predictions")
    axes[1].hist(tuned.residual_actual_minus_predicted, bins=60)
    axes[1].set(xlabel="Actual ADR - predicted ADR", ylabel="Bookings", title="Validation prediction errors")
    fig.savefig(destination / "prediction_errors.png", dpi=160)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(20, 9), layout="constrained")
    plot_tree(
        fitted.named_steps["model"], max_depth=2,
        feature_names=fitted.named_steps["preprocessor"].get_feature_names_out(),
        filled=True, rounded=True, fontsize=8, ax=ax,
    )
    ax.set_title("Tuned tree: first levels only. Numeric thresholds use scaled units; values predict ADR.")
    fig.savefig(destination / "tree_first_levels.png", dpi=160)
    plt.close(fig)


def run_experiment(raw, output_dir=OUTPUT, artifact_dir=ARTIFACTS, *,
                   param_grid=None, n_splits=5, n_jobs=1, make_plots=True,
                   input_description="Supplied training DataFrame"):
    """Run only on supplied training rows; CLI supplies the existing shared train.csv."""
    start = perf_counter()
    # Prepare the regression data, separate the predictors from ADR, and create the folds.
    # Zero-night bookings are excluded; missing Children stay missing until pipeline fitting.
    frame, exclusions = prepare_training_frame(raw)
    X, y = frame[PREDICTOR_COLUMNS], frame[TARGET_COLUMN]
    groups, folds = make_folds(X, y, n_splits)
    grid = PARAM_GRID if param_grid is None else param_grid
    # Create the output folders and save which fold each booking belongs to.
    # Also save the excluded bookings and their reasons so we can inspect them later.
    output_dir, artifact_dir = Path(output_dir), Path(artifact_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    artifact_dir.mkdir(parents=True, exist_ok=True)
    assignments = np.zeros(len(X), dtype=int)
    for number, (_, validation) in enumerate(folds, start=1):
        assignments[validation] = number
    pd.DataFrame({
        "shared_train_record_number": X.index.to_numpy() + 1,
        "predictor_group": groups, "validation_fold": assignments,
    }).to_csv(output_dir / "fold_assignments.csv", index=False)
    exclusions.to_csv(output_dir / "preparation_exclusions.csv", index=False)

    # Prepare containers for the scores, predictions, fitted pipelines and reload checks.
    results, fold_tables, prediction_tables, diagnostics = [], [], [], []
    fitted_models, best_parameters, reload_checks = {}, {}, {}
    print(f"Training rows: {len(X):,}; groups: {len(np.unique(groups)):,}; folds: {n_splits}", flush=True)
    # Run twice: the baseline uses default tree settings (an empty grid is one candidate).
    # The tuned run tries the parameter combinations in the grid. Both use the same folds.
    for status, settings in (("baseline", {}), ("tuned", grid)):
        pipeline = build_modeling_pipeline(DecisionTreeRegressor(random_state=RANDOM_STATE))
        print(f"{status}: {len(ParameterGrid(settings))} setting(s), ranked by mean validation RMSE", flush=True)
        # Train and validate each candidate, then select the one with the lowest mean RMSE.
        # refit="rmse" also fits the winning pipeline on all supplied development rows.
        search = GridSearchCV(
            pipeline, settings, scoring=SCORING, refit="rmse", cv=folds,
            n_jobs=n_jobs, error_score="raise", return_train_score=True,
        )
        search_start = perf_counter()
        search.fit(X, y)
        search_seconds = perf_counter() - search_start
        pd.DataFrame(search.cv_results_).to_csv(output_dir / f"{status}_tuning_results.csv", index=False)
        # Read the winning candidate's settings, timings and scores from the search results.
        i, cv = search.best_index_, search.cv_results_
        row = {
            "task": "regression", "model": "decision_tree", "status": status,
            "features": "original", "fit_seconds": float(cv["mean_fit_time"][i]),
            "search_seconds": search_seconds,
            "settings": json.dumps(search.best_params_, sort_keys=True),
        }
        # sklearn stores error scores as negative numbers so higher search scores are better.
        # Convert MAE, MSE and RMSE back to positive errors; leave R2 unchanged.
        for metric in SCORING:
            sign = 1 if metric == "r2" else -1
            row[metric] = float(sign * cv[f"mean_test_{metric}"][i])
            row[f"{metric}_std"] = float(cv[f"std_test_{metric}"][i])
            row[f"train_{metric}"] = float(sign * cv[f"mean_train_{metric}"][i])
        results.append(row)
        print(f"  Mean validation RMSE: {row['rmse']:.4f}; settings: {search.best_params_}", flush=True)
        # Repeat the winning settings on the same folds to save detailed scores and predictions.
        # Check that these validation scores agree with the search; this is not a new test set.
        diagnostic_start = perf_counter()
        fold_table, predictions = evaluate_folds(search.best_estimator_, X, y, folds, status)
        diagnostic_seconds = perf_counter() - diagnostic_start
        for metric in SCORING:
            measured = fold_table.loc[fold_table["split"].eq("validation"), metric].mean()
            if not np.isclose(measured, row[metric], rtol=1e-10, atol=1e-10):
                raise RuntimeError(f"Diagnostic and search scores disagree for {status} {metric}")
        # Combine all validation-fold predictions into one diagnostic score per metric.
        # Keep these pooled scores separate from the main averages of the five fold scores.
        diagnostics.append({
            "status": status, "summary": "pooled_out_of_fold_selection_diagnostic",
            "diagnostic_seconds": diagnostic_seconds,
            **metric_values(predictions.actual_adr, predictions.predicted_adr),
        })
        fold_tables.append(fold_table)
        prediction_tables.append(predictions)
        # Keep the full-development fitted pipeline and record its settings and tree size.
        fitted_models[status] = search.best_estimator_
        tree = search.best_estimator_.named_steps["model"]
        best_parameters[status] = {
            "selected_grid_parameters": search.best_params_,
            "all_model_parameters": tree.get_params(),
            "fitted_depth": int(tree.get_depth()), "fitted_leaves": int(tree.get_n_leaves()),
            "full_training_refit_seconds": float(search.refit_time_),
        }
        # Save the complete pipeline: input cleanup, fitted preprocessing and the trained tree.
        artifact = artifact_dir / f"decision_tree_{status}_pipeline.joblib"
        joblib.dump(search.best_estimator_, artifact, compress=3)
        # Reload it and confirm that predictions match exactly, including examples with missing fields.
        # Ordinary input fields only: no ADR or eventual outcome is needed to predict.
        missing_positions = np.flatnonzero(X["Children"].isna() | X["Country"].isna())
        positions = np.unique(np.concatenate([np.arange(min(20, len(X))), missing_positions]))
        example = raw.loc[X.index[positions], PREDICTOR_COLUMNS]
        expected = search.best_estimator_.predict(example)
        actual = joblib.load(artifact).predict(example)
        np.testing.assert_allclose(actual, expected, rtol=0, atol=0)
        reload_checks[status] = {"artifact": str(artifact), "checked_rows": len(example), "predictions_match": True}

    # Save the baseline/tuned summary, individual fold scores, validation predictions and best settings.
    table = pd.DataFrame(results)
    predictions = pd.concat(prediction_tables, ignore_index=True)
    table.to_csv(output_dir / "results.csv", index=False)
    pd.concat(fold_tables, ignore_index=True).to_csv(output_dir / "cv_fold_metrics.csv", index=False)
    predictions.to_csv(output_dir / "validation_predictions.csv", index=False)
    pd.DataFrame(diagnostics).to_csv(output_dir / "oof_diagnostics.csv", index=False)
    (output_dir / "best_parameters.json").write_text(json.dumps(best_parameters, indent=2), encoding="utf-8")
    # Optionally plot the RMSE comparison, validation prediction errors and first levels of the tuned tree.
    if make_plots:
        save_figures(table, predictions, fitted_models["tuned"], output_dir / "figures")
    # Record how the experiment was run: data counts, features, folds, search grid and package versions.
    # File fingerprints identify the source version; reload checks show the saved pipelines worked.
    source_paths = [Path(__file__), PROJECT_ROOT / "src/preprocessing/regression/preprocessing.py",
                    PROJECT_ROOT / "src/preprocessing/shared.py"]
    metadata = {
        "target": TARGET_COLUMN, "input": input_description,
        "input_rows": len(raw), "eligible_training_rows": len(X), "excluded_zero_night_rows": len(exclusions),
        "predictors": PREDICTOR_COLUMNS, "excluded_predictors": EXCLUDED_PREDICTORS,
        "random_state": RANDOM_STATE, "folds": n_splits, "predictor_groups": len(np.unique(groups)),
        "cv": "GroupKFold(shuffle=True); identical cleaned predictor rows stay together",
        "selection_metric": "lowest mean fold RMSE", "fold_std_ddof": 0,
        "search_grid": grid, "tuned_candidates": len(ParameterGrid(grid)), "parallel_jobs": n_jobs,
        "test_data_used": False,
        "interpretation": "CV scores select settings. OOF diagnostics reuse these folds, not nested CV. Final test evaluation is pending frozen team choices.",
        "fit_seconds_definition": "Mean training-fold pipeline fit time for selected settings; search_seconds includes search and full-training refit. Diagnostics run separately.",
        "packages": {name: version(name) for name in ("numpy", "pandas", "scikit-learn", "joblib", "matplotlib")},
        "source_sha256": {str(path.relative_to(PROJECT_ROOT)): hashlib.sha256(path.read_bytes()).hexdigest() for path in source_paths},
        "artifact_reload_checks": reload_checks,
        "total_seconds": perf_counter() - start,
    }
    (output_dir / "experiment_metadata.json").write_text(json.dumps(metadata, indent=2), encoding="utf-8")
    # Display the main results and output locations, then return the baseline/tuned results table.
    print(table[["status", "mae", "rmse", "rmse_std", "r2"]].to_string(index=False), flush=True)
    print(f"Reports: {output_dir}\nPipelines: {artifact_dir}\nReserved test set was not used.", flush=True)
    return table


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--jobs", type=int, default=1, help="Parallel search workers (default: 1; -1 uses all CPUs)")
    args = parser.parse_args()
    if args.jobs == 0 or args.jobs < -1:
        parser.error("--jobs must be -1 or a positive integer")
    source = {"path": str(TRAIN_INPUT), "sha256": hashlib.sha256(TRAIN_INPUT.read_bytes()).hexdigest()}
    run_experiment(load_training_frame(), n_jobs=args.jobs, input_description=source)


if __name__ == "__main__":
    main()
