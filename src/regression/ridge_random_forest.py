from pathlib import Path
from functools import partial
import sys
from time import perf_counter

import joblib
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.decomposition import PCA
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import Ridge
from sklearn.model_selection import GridSearchCV, GroupKFold
from sklearn.pipeline import Pipeline

PROJECT_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(PROJECT_ROOT))

# import from src/preprocessing/regression/preprocessing.py
from src.preprocessing.regression.preprocessing import (
    PREDICTOR_COLUMNS,
    RANDOM_STATE,
    TARGET_COLUMN,
    RegressionInputCleaner,
    build_modeling_pipeline,
    build_preprocessor,
    load_training_frame,
    prepare_training_frame,
)

OUTPUT = PROJECT_ROOT / "outputs/regression/ridge_rf"
ARTIFACTS = PROJECT_ROOT / "artifacts/regression"
# we want higher scores to be considered better, so take negative for numbers where lower is better
SCORING = {
    "mae": "neg_mean_absolute_error",
    "mse": "neg_mean_squared_error",
    "rmse": "neg_root_mean_squared_error",
    "r2": "r2",
}
ALPHAS = [0.01, 0.1, 1, 10, 100, 1000]

# try every setting in the grid on the 5 folds and keep the one with lowest mean rmse
def run(name, status, features, pipeline, grid, *, X, y, folds, results):
    start = perf_counter()
    search = GridSearchCV(pipeline, grid, scoring=SCORING, refit="rmse", cv=folds)
    search.fit(X, y)
    cv, i = search.cv_results_, search.best_index_
    # add this dictionary to results
    results.append(
        {
            "task": "regression",
            "model": name,
            "status": status,
            "features": features,
            # store the best scores
            "mae": -cv["mean_test_mae"][i],
            "mse": -cv["mean_test_mse"][i],
            "rmse": -cv["mean_test_rmse"][i],
            "rmse_std": cv["std_test_rmse"][i],
            "r2": cv["mean_test_r2"][i],
            "fit_seconds": cv["mean_fit_time"][i],
            "search_seconds": perf_counter() - start,
            "settings": search.best_params_ or "default",
        }
    )
    pd.DataFrame(cv).to_csv(
        # example: outputs/regression/ridge_rf/search_ridge_original_tuned.csv.
        OUTPUT / f"search_{name}_{features}_{status}.csv",
        index=False,  # remove row numbers
    )
    # print the result we've just appended
    print(results[-1], flush=True)
    return search


def main():
    # same training rows, groups and 5 folds as the milestone 1 baseline
    frame, _ = prepare_training_frame(load_training_frame())
    X, y = frame[PREDICTOR_COLUMNS], frame[TARGET_COLUMN]
    groups = X.groupby(PREDICTOR_COLUMNS, dropna=False, sort=False).ngroup()
    folds = list(
        GroupKFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE).split(X, y, groups)
    )
    OUTPUT.mkdir(parents=True, exist_ok=True)
    ARTIFACTS.mkdir(parents=True, exist_ok=True)
    results = []


    run_experiment = partial(run, X=X, y=y, folds=folds, results=results)

    # ridge baseline
    run_experiment("ridge", "baseline", "original", build_modeling_pipeline(Ridge()), {})
    # ridge tuned
    ridge = run_experiment(
        "ridge",
        "tuned",
        "original",
        build_modeling_pipeline(Ridge()),
        {"model__alpha": ALPHAS},
    )

    # build new pipeline that has pca.
    pca_pipeline = Pipeline(
        [
            ("cleaner", RegressionInputCleaner()),
            ("preprocessor", build_preprocessor()),
            ("pca", PCA(svd_solver="covariance_eigh")),
            ("model", Ridge()),
        ]
    )
    # same ridge but on pca components (pca is fitted inside each training fold only)
    pca_ridge = run_experiment(
        "ridge",
        "tuned",
        "pca",
        pca_pipeline,
        {
            "pca__n_components": [10, 20, 30, 40, 60, 80, 100, 150, 200],
            "model__alpha": ALPHAS,
        },
    )

    # random forest baseline is the sklearn default (100 trees, all columns tried at each split)
    forest = RandomForestRegressor(random_state=RANDOM_STATE, n_jobs=-1)
    # rf baseline
    run_experiment("random_forest", "baseline", "original", build_modeling_pipeline(forest), {})
    # rf tuned
    forest = run_experiment(
        "random_forest",
        "tuned",
        "original",
        build_modeling_pipeline(forest),
        {
            "model__n_estimators": [200],
            "model__max_features": [0.2, 0.3, 0.5, 1.0],
            "model__min_samples_leaf": [1, 2, 4],
        },
    )

    # make a table out of results
    table = pd.DataFrame(results)
    # save table to outputs/regression/ridge_rf/results.csv
    table.to_csv(OUTPUT / "results.csv", index=False)
    print(
        table[
            ["model", "status", "features", "mae", "rmse", "r2", "fit_seconds"]
        ].to_string(index=False)
    )

    # save the best fitted pipeline objects (trained on full training set) to artifacts/{}
    joblib.dump(ridge.best_estimator_, ARTIFACTS / "ridge_tuned.joblib")
    joblib.dump(pca_ridge.best_estimator_, ARTIFACTS / "ridge_pca_tuned.joblib")
    joblib.dump(
        forest.best_estimator_, ARTIFACTS / "random_forest_tuned.joblib", compress=3
    )

    # =========================================================
    # PLOTS
    # =========================================================

    # prepare data for PCA
    prepared = pca_pipeline[:2].fit_transform(X)
    # explained variance of pca on prepared (just for the plot)
    explained = np.cumsum(
        PCA(svd_solver="covariance_eigh").fit(prepared).explained_variance_ratio_
    )
    # the best number of components we got from GridSearchCV
    chosen = pca_ridge.best_params_["pca__n_components"]
    # print explained variance of chosen
    print(f"pca keeps {chosen} components = {explained[chosen - 1]:.1%} of the variance")
    # convert results to table
    cv = pd.DataFrame(pca_ridge.cv_results_)
    # filter results table for best alpha (hold alpha constant to plot)
    cv = cv[cv.param_model__alpha == pca_ridge.best_params_["model__alpha"]]

    # create figure with two plots
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.5), layout="constrained")

    # first plot: explained variance
    axes[0].plot(range(1, 201), explained[:200])
    axes[0].axvline(
        chosen,
        color="gray",
        linestyle=":",
        label=f"chosen: {chosen} ({explained[chosen - 1]:.1%})",
    )
    axes[0].set(
        xlabel="number of components",
        ylabel="cumulative explained variance",
        title="PCA explained variance",
    )
    axes[0].legend()

    # second plot: number of components at best alpha vs. rmse
    axes[1].plot(
        cv.param_pca__n_components, -cv.mean_test_rmse, marker="o", label="ridge + pca"
    )
    axes[1].axhline(-ridge.best_score_, color="red", linestyle="--", label="ridge, no pca")
    axes[1].set(
        xlabel="number of components",
        ylabel="CV RMSE (EUR)",
        title="Ridge with and without PCA",
    )
    axes[1].legend()
    fig.savefig(OUTPUT / "pca_ridge.png", dpi=150)

    # graph of rmse and r2 of all five experiments side by side
    labels = table.model + "\n" + table.status + " (" + table.features + ")"
    # create figure with two plots
    fig, axes = plt.subplots(1, 2, figsize=(13, 4.5), layout="constrained")
    axes[0].bar(labels, table.rmse)
    axes[0].set(ylabel="CV RMSE (EUR)", title="RMSE (lower is better)")
    axes[1].bar(labels, table.r2)
    axes[1].set(ylabel="CV R²", title="R² (higher is better)")
    for ax in axes:
        ax.tick_params(axis="x", labelsize=8)
    fig.savefig(OUTPUT / "comparison.png", dpi=150)


if __name__ == "__main__":
    main()
