"""Compare seven recorded regression configurations without fitting any models."""

import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
BASE = ROOT / "outputs/regression"
OUTPUT = ROOT / "outputs/supervised_comparison/regression"
CONFIGS = [
    ("Ridge baseline", "ridge", "baseline", "original", "ridge_rf", "#386cb0", "//"),
    ("Ridge tuned", "ridge", "tuned", "original", "ridge_rf", "#386cb0", ""),
    ("Random Forest baseline", "random_forest", "baseline", "original", "ridge_rf", "#087e79", "//"),
    ("Random Forest tuned", "random_forest", "tuned", "original", "ridge_rf", "#087e79", ""),
    ("Decision Tree baseline", "decision_tree", "baseline", "original", "decision_tree", "#b87532", "//"),
    ("Decision Tree tuned", "decision_tree", "tuned", "original", "decision_tree", "#b87532", ""),
    ("Ridge + PCA", "ridge", "tuned", "pca", "ridge_rf", "#386cb0", ".."),
]
METRICS = {"mae": "MAE (lower is better)", "mse": "MSE (lower is better)",
           "rmse": "RMSE (lower is better)", "r2": "R² (higher is better)"}


def load_results():
    summaries = {name: pd.read_csv(BASE / name / "results.csv") for name in ("ridge_rf", "decision_tree")}
    rows, fold_rows = [], []
    for label, model, status, features, directory, *_ in CONFIGS:
        source = summaries[directory]
        match = source.loc[(source.model == model) & (source.status == status) & (source.features == features)]
        if len(match) != 1:
            raise ValueError(f"{label}: expected exactly one saved result")
        recorded = match.iloc[0]
        filename = (f"search_{model}_{features}_{status}.csv" if directory == "ridge_rf"
                    else f"{status}_tuning_results.csv")
        search = pd.read_csv(BASE / directory / filename)
        if not np.isfinite(search.mean_test_rmse).all():
            raise ValueError(f"{label}: non-finite search scores")
        selected = search.loc[search.mean_test_rmse.idxmax()]  # Negated error: higher is better.
        row = {"configuration": label, "model": model, "status": status, "features": features,
               "source": (BASE / directory / filename).relative_to(ROOT).as_posix(),
               "fit_seconds": recorded.fit_seconds, "search_seconds": recorded.search_seconds,
               "settings": selected["params"]}
        values_by_metric = {}
        for metric in METRICS:
            sign = 1 if metric == "r2" else -1
            values = sign * np.array([selected[f"split{k}_test_{metric}"] for k in range(5)], dtype=float)
            if not np.isfinite(values).all() or (metric != "r2" and (values < 0).any()):
                raise ValueError(f"{label}: invalid fold {metric}")
            row[metric], row[f"{metric}_std"] = values.mean(), values.std(ddof=0)
            values_by_metric[metric] = values
            if not np.isclose(row[metric], recorded[metric], rtol=1e-9, atol=1e-9):
                raise ValueError(f"{label}: selected fold {metric} disagrees with saved results")
        if not np.allclose(values_by_metric["mse"], values_by_metric["rmse"] ** 2):
            raise ValueError(f"{label}: per-fold MSE and RMSE are inconsistent")
        train_columns = [f"split{k}_train_rmse" for k in range(5)]
        if all(key in selected.index for key in train_columns):
            training = -selected[train_columns].to_numpy(dtype=float)
            if not np.isfinite(training).all() or (training < 0).any():
                raise ValueError(f"{label}: invalid training RMSE")
            row["train_rmse"] = training.mean()
            row["rmse_gap"] = row["rmse"] - training.mean()
        for k in range(5):
            fold_rows.append({"configuration": label, "fold": k,
                              **{metric: values_by_metric[metric][k] for metric in METRICS}})
        if features == "pca":
            row["components"] = int(selected["param_pca__n_components"])
        rows.append(row)
    table = pd.DataFrame(rows)
    if not np.isfinite(table[["fit_seconds", "search_seconds"]].to_numpy()).all():
        raise ValueError("Missing/non-finite recorded timings")
    return table, pd.DataFrame(fold_rows)


def save(fig, name, note="Five-fold development validation; population SD (ddof=0). Lower errors and higher R² are better."):
    fig.text(.01, -.01, note, fontsize=9, color="#526677")
    fig.savefig(OUTPUT / name, format="svg", bbox_inches="tight", facecolor="white")
    plt.close(fig)


def bars(ax, values, title, errors=None, best=None):
    values = np.asarray(values)
    padding = max(np.ptp(values), np.max(np.abs(values)), .01) * .02
    for i, config in enumerate(CONFIGS):
        ax.barh(i, values[i], color=config[5], hatch=config[6], alpha=.65 if config[6] else 1,
                edgecolor="#d39800" if i == best else "white", linewidth=2 if i == best else .5)
        spread = errors[i] if errors is not None else 0
        if errors is not None:
            ax.errorbar(values[i], i, xerr=spread, color="#203243", capsize=3, fmt="none")
        ax.text(values[i] + spread + padding, i, f"{values[i]:.4f}", va="center", fontsize=9)
    ax.set(yticks=np.arange(len(values)), yticklabels=[c[0] for c in CONFIGS], title=title)
    ax.invert_yaxis()
    left = min(0, values.min() - padding * 2)
    ax.set_xlim(left, (values + (np.asarray(errors) if errors is not None else 0)).max() + padding * 10)
    ax.grid(axis="x", alpha=.15)
    ax.set_axisbelow(True)


def plot_metrics(table):
    fig, ax = plt.subplots(figsize=(11, 6), layout="constrained")
    bars(ax, table.rmse, "Mean validation RMSE; gold outline = lowest error", table.rmse_std.to_numpy(), int(table.rmse.argmin()))
    save(fig, "01_validation_rmse.svg")
    fig, axes = plt.subplots(2, 2, figsize=(15, 10), layout="constrained")
    for ax, (metric, title) in zip(axes.flat, METRICS.items()):
        bars(ax, table[metric], title)
    save(fig, "02_validation_metrics.svg", "Separate metric scales. MSE and RMSE are each averaged from their own five fold values.")


def plot_tuning(table):
    fig, axes = plt.subplots(1, 2, figsize=(13, 5), layout="constrained")
    changes = []
    families = ["ridge", "random_forest", "decision_tree"]
    for ax, metric in zip(axes, ("rmse", "mae")):
        for i, model in enumerate(families):
            pair = table.loc[(table.model == model) & (table.features == "original")].set_index("status")
            baseline, tuned = pair.loc["baseline", metric], pair.loc["tuned", metric]
            color = CONFIGS[[0, 2, 4][i]][5]
            ax.bar(i - .18, baseline, width=.36, color=color, alpha=.55, hatch="//", label="Baseline" if i == 0 else None)
            ax.bar(i + .18, tuned, width=.36, color=color, label="Tuned" if i == 0 else None)
            for x, value in ((i - .18, baseline), (i + .18, tuned)):
                ax.annotate(f"{value:.3f}", (x, value), xytext=(0, 4), textcoords="offset points", ha="center", fontsize=9)
            reduction = baseline - tuned
            percentage = 100 * reduction / baseline if baseline else np.nan
            ax.text(i, max(baseline, tuned) * 1.16, f"Reduction: {reduction:.3f}\n({percentage:+.2f}%)", ha="center", fontsize=9)
            changes.append({"model": model, "metric": metric, "baseline": baseline,
                            "tuned": tuned, "reduction": reduction, "reduction_percent": percentage})
        ax.set(xticks=range(3), xticklabels=["Ridge", "Random Forest", "Decision Tree"],
               title=f"Validation {metric.upper()}", ylabel="Error (lower is better)")
        ax.set_ylim(0, table.loc[table.features == "original", metric].max() * 1.45)
        ax.legend()
    save(fig, "03_baseline_vs_tuned.svg", "Positive reduction = improvement; negative reduction = deterioration. Identical results remain identical.")
    pd.DataFrame(changes).to_csv(OUTPUT / "tuning_changes.csv", index=False)


def plot_generalization_and_runtime(table):
    supported = table.dropna(subset=["train_rmse"]).copy()
    if supported.empty:
        raise ValueError("No recorded paired training/validation RMSE for generalization figure")
    fig, axes = plt.subplots(1, 2, figsize=(12, 5), layout="constrained")
    y = np.arange(len(supported))
    axes[0].barh(y - .18, supported.train_rmse, height=.36, label="Training", color="#8391a2")
    axes[0].barh(y + .18, supported.rmse, height=.36, label="Validation", color="#b87532")
    axes[0].set(yticks=y, yticklabels=supported.configuration, title="Recorded mean RMSE", xlabel="RMSE")
    axes[0].invert_yaxis()
    axes[0].legend()
    axes[1].barh(y, supported.rmse_gap, color="#b87532")
    for i, gap in enumerate(supported.rmse_gap):
        axes[1].annotate(f"{gap:.4f}", (gap, i), xytext=(5, 0), textcoords="offset points", va="center")
    axes[1].set(yticks=y, yticklabels=[], title="Validation minus training RMSE")
    axes[1].invert_yaxis()
    axes[1].margins(x=.25)
    save(fig, "04_generalization.svg", "Only configurations with saved training RMSE are included; no missing values were estimated.")
    fig, axes = plt.subplots(1, 2, figsize=(16, 6), layout="constrained")
    bars(axes[0], table.fit_seconds, "Mean selected-configuration CV fit time (seconds)")
    bars(axes[1], table.search_seconds, "Recorded total CV/search time (seconds)")
    save(fig, "05_runtime.svg", "Recorded wall times, not a controlled hardware benchmark. Baseline totals include one-candidate CV; totals may include refitting.")


def plot_pca(table):
    original = table.loc[(table.model == "ridge") & (table.status == "tuned") & (table.features == "original")].iloc[0]
    pca = table.loc[table.features == "pca"].iloc[0]
    categories = pd.read_csv(BASE / "categorical_cardinality.csv")
    inventory = pd.read_csv(BASE / "column_inventory.csv")
    numeric = inventory.loc[(inventory.role == "predictor") & inventory.dtype.str.startswith(("float", "int"))]
    # Reconstruct the full-training encoded dimension from saved audit counts.
    # Missing categories receive Unknown; missing numeric columns add indicators.
    encoded = int(categories.distinct_nonmissing_categories.sum() + (categories.missing_rows > 0).sum()
                  + len(numeric) + (numeric.missing_rows > 0).sum())
    comparison = pd.DataFrame([original, pca]).copy()
    comparison["model_input_dimensions"] = [encoded, int(pca.components)]
    comparison.to_csv(OUTPUT / "pca_tradeoff.csv", index=False)
    fig, axes = plt.subplots(2, 3, figsize=(12, 8), layout="constrained")
    panels = [("mae", "Validation MAE (lower better)"), ("rmse", "Validation RMSE (lower better)"),
              ("r2", "Validation R² (higher better)"), ("model_input_dimensions", "Encoded features / PCA components"),
              ("fit_seconds", "Mean CV fit time (seconds)")]
    for ax, (key, title) in zip(axes.flat, panels):
        values = comparison[key].to_numpy(dtype=float)
        columns = ax.bar([0, 1], values, color="#386cb0")
        columns[1].set_hatch("..")
        columns[1].set_alpha(.7)
        for i, value in enumerate(values):
            ax.annotate(f"{value:.4f}" if key != "model_input_dimensions" else f"{value:.0f}",
                        (i, value), xytext=(0, 4), textcoords="offset points", ha="center")
        ax.set(xticks=[0, 1], xticklabels=["Ridge tuned", "Ridge + PCA"], title=title)
        ax.margins(y=.25)
    axes.flat[-1].set_visible(False)
    save(fig, "06_pca_tradeoff.svg", "Same saved Ridge experiments. Original encoded dimensions reconstructed from recorded inventories; PCA count from selected search parameters.")


def main():
    table, folds = load_results()
    OUTPUT.mkdir(parents=True, exist_ok=True)
    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 10, "svg.fonttype": "none"})
    table.to_csv(OUTPUT / "all_metrics.csv", index=False)
    table.sort_values("rmse", kind="stable").to_csv(OUTPUT / "ranking.csv", index=False)
    folds.to_csv(OUTPUT / "fold_metrics.csv", index=False)
    plot_metrics(table)
    plot_tuning(table)
    plot_generalization_and_runtime(table)
    plot_pca(table)
    (OUTPUT / "methodology.json").write_text(json.dumps({
        "configurations": len(table), "development_rows": 63125, "folds": 5, "std_ddof": 0,
        "selection": "minimum mean fold RMSE", "test_data_used": False, "training_performed": False,
        "note": "GridSearchCV test_* fields are validation scores, not reserved test-set scores. Errors are sign-corrected."
    }, indent=2), encoding="utf-8")
    print(table[["configuration", "mae", "mse", "rmse", "rmse_std", "r2"]].to_string(index=False))
    print(f"Saved six SVG figures and supporting CSVs to {OUTPUT}")


if __name__ == "__main__":
    main()
