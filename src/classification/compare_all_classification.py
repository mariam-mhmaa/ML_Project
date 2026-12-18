"""Compare eight saved classification configurations; never train or open test data."""

import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import (confusion_matrix, roc_curve, roc_auc_score,
                             precision_recall_curve, average_precision_score)

ROOT = Path(__file__).resolve().parents[2]
OUTPUT = ROOT / "outputs/supervised_comparison/classification"
OLD = ROOT / "outputs/classification/milestone2"
TREE = ROOT / "outputs/classification/milestone2_shared/decision_tree"
CONFIGS = [
    ("Random Forest baseline", OLD / "random_forest/baseline", "#087e79", "--", "//"),
    ("Random Forest tuned", OLD / "random_forest/tuned", "#087e79", "-", ""),
    ("Logistic Regression baseline", OLD / "logistic_regression/baseline", "#386cb0", "--", "//"),
    ("Logistic Regression tuned", OLD / "logistic_regression/tuned", "#386cb0", "-", ""),
    ("Decision Tree baseline", TREE / "baseline", "#b87532", "--", "//"),
    ("Decision Tree tuned", TREE / "tuned", "#b87532", "-", ""),
    ("Logistic Regression + PCA", OLD / "dimensionality_reduction/pca", "#386cb0", ":", ".."),
    ("Logistic Regression + LDA", OLD / "dimensionality_reduction/lda", "#386cb0", "-.", "xx"),
]
METRICS = {"accuracy": "Accuracy", "precision": "Precision", "recall": "Recall",
           "f1": "F1", "roc_auc": "ROC-AUC", "average_precision": "Average Precision (AP)"}


def load_results():
    rows, predictions, searches, fold_tables = [], {}, {}, []
    reference = None
    for label, folder, *_ in CONFIGS:
        folds = pd.read_csv(folder / "fold_metrics.csv").sort_values("fold")
        summary = pd.read_csv(folder / "summary.csv")
        pred = pd.read_csv(folder / "oof_predictions.csv").sort_values("row_index")
        if len(summary) != 1 or len(folds) != 5 or set(folds.fold) != set(range(5)):
            raise ValueError(f"{label}: expected one summary and five unique folds")
        if len(pred) != 63329 or not np.array_equal(pred.row_index, np.arange(63329)):
            raise ValueError(f"{label}: OOF rows must cover all 63,329 development records once")
        alignment = pred[["row_index", "fold", "actual"]].to_numpy()
        if reference is not None and not np.array_equal(alignment, reference):
            raise ValueError(f"{label}: row order, labels or folds differ across experiments")
        reference = alignment
        if (set(pred.actual) != {0, 1} or not pred.predicted.isin([0, 1]).all()
                or not pred.fold.isin(range(5)).all()
                or not np.isfinite(pred.probability_canceled).all()
                or not pred.probability_canceled.between(0, 1).all()):
            raise ValueError(f"{label}: invalid binary predictions/probabilities")
        row = {"configuration": label, "source": folder.relative_to(ROOT).as_posix()}
        for part in ("train", "val"):
            for metric in METRICS:
                values = folds[f"{part}_{metric}"].to_numpy(dtype=float)
                if not np.isfinite(values).all() or ((values < 0) | (values > 1)).any():
                    raise ValueError(f"{label}: invalid {part}_{metric}")
                mean = values.mean()
                if not np.isclose(mean, summary.iloc[0][f"{part}_{metric}_mean"], atol=1e-10, rtol=0):
                    raise ValueError(f"{label}: fold scores disagree with summary")
                row[f"{part}_{metric}_mean"] = mean
                row[f"{part}_{metric}_std"] = values.std(ddof=0)
        row["f1_gap"] = row["train_f1_mean"] - row["val_f1_mean"]
        matrix = confusion_matrix(pred.actual, pred.predicted, labels=[0, 1])
        for key, value in zip(("tn", "fp", "fn", "tp"), matrix.ravel()):
            row[f"oof_{key}"] = int(value)
        row["oof_roc_auc"] = roc_auc_score(pred.actual, pred.probability_canceled)
        row["oof_average_precision"] = average_precision_score(pred.actual, pred.probability_canceled)
        for key in ("fit_seconds_mean", "search_seconds", "model_input_features"):
            row[key] = summary.iloc[0][key]
        rows.append(row)
        predictions[label] = pred
        fold_tables.append(folds.assign(configuration=label))
        if (folder / "search_results.csv").exists():
            search = pd.read_csv(folder / "search_results.csv")
            if not np.isfinite(search.mean_test_score).all():
                raise ValueError(f"{label}: invalid search scores")
            if not np.isclose(search.mean_test_score.max(), row["val_f1_mean"], atol=1e-10, rtol=0):
                raise ValueError(f"{label}: selected F1 differs from best saved search score")
            searches[label] = search
    return pd.DataFrame(rows), predictions, searches, pd.concat(fold_tables, ignore_index=True)


def save(fig, name, note="Five-fold development validation; population SD (ddof=0). Not final test results."):
    fig.text(.01, -.01, note, fontsize=9, color="#526677")
    fig.savefig(OUTPUT / name, format="svg", bbox_inches="tight", facecolor="white")
    plt.close(fig)


def bars(ax, values, title, errors=None, highlight=None):
    values = np.asarray(values)
    y = np.arange(len(values))
    for i, (_, _, color, _, hatch) in enumerate(CONFIGS):
        ax.barh(i, values[i], color=color, hatch=hatch, alpha=.65 if hatch else 1,
                edgecolor="#d39800" if i == highlight else "white", linewidth=2 if i == highlight else .5)
        if errors is not None:
            ax.errorbar(values[i], i, xerr=errors[i], color="#203243", capsize=3, fmt="none")
        ax.text(values[i] + (errors[i] if errors is not None else 0) + .012, i,
                f"{values[i]:.4f}", va="center", fontsize=9)
    ax.set(yticks=y, yticklabels=[c[0] for c in CONFIGS], xlim=(0, 1.16), title=title)
    ax.invert_yaxis()
    ax.tick_params(labelsize=9)
    ax.grid(axis="x", alpha=.15)
    ax.set_axisbelow(True)


def plot_scores(table):
    best = int(table.val_f1_mean.to_numpy().argmax())
    fig, ax = plt.subplots(figsize=(11, 6), layout="constrained")
    bars(ax, table.val_f1_mean, "Validation F1 (higher is better; gold outline = best)",
         table.val_f1_std.to_numpy(), best)
    save(fig, "01_validation_f1.svg")
    fig, axes = plt.subplots(2, 3, figsize=(20, 11), layout="constrained")
    for ax, (key, title) in zip(axes.flat, METRICS.items()):
        bars(ax, table[f"val_{key}_mean"], title)
    save(fig, "02_validation_metrics.svg", "Mean validation-fold metrics; positive class IsCanceled=1. AP is not trapezoidal PR-AUC.")
    fig, axes = plt.subplots(1, 2, figsize=(15, 6), layout="constrained")
    y = np.arange(len(table))
    axes[0].barh(y - .18, table.train_f1_mean, height=.36, color="#8391a2", label="Training")
    axes[0].barh(y + .18, table.val_f1_mean, height=.36, color="#087e79", label="Validation")
    axes[0].set(yticks=y, yticklabels=table.configuration, xlim=(0, 1.05), title="Mean training and validation F1")
    axes[0].invert_yaxis()
    axes[0].legend()
    axes[1].barh(y, table.f1_gap, color=[c[2] for c in CONFIGS])
    for i, gap in enumerate(table.f1_gap):
        axes[1].annotate(f"{gap:.4f}", (gap, i), xytext=(5, 0), textcoords="offset points", va="center")
    axes[1].set(yticks=y, yticklabels=[], title="Training minus validation F1")
    axes[1].invert_yaxis()
    axes[1].margins(x=.25)
    save(fig, "03_generalization.svg", "Larger positive gaps suggest more memorization; assess gaps alongside validation F1.")


def plot_predictions(table, predictions):
    matrices = [confusion_matrix(predictions[c[0]].actual, predictions[c[0]].predicted, labels=[0, 1]) for c in CONFIGS]
    fig, axes = plt.subplots(2, 4, figsize=(17, 9), layout="constrained")
    maximum = max(m.max() for m in matrices)
    for ax, config, matrix in zip(axes.flat, CONFIGS, matrices):
        image = ax.imshow(matrix, cmap="Blues", vmin=0, vmax=maximum)
        for (r, c), count in np.ndenumerate(matrix):
            ax.text(c, r, f"{(('TN', 'FP'), ('FN', 'TP'))[r][c]}\n{count:,}", ha="center", va="center",
                    color="white" if count > maximum / 2 else "#203243")
        ax.set(title=config[0], xticks=[0, 1], yticks=[0, 1],
               xticklabels=["0: not canceled", "1: canceled"], yticklabels=["0", "1"],
               xlabel="Predicted", ylabel="Actual")
        ax.tick_params(labelsize=9)
    fig.colorbar(image, ax=axes.ravel().tolist(), shrink=.65, label="Booking count (same scale)")
    save(fig, "04_confusion_matrices.svg", "Pooled cross-validation OOF counts; each matrix contains 63,329 bookings. Positive class = canceled.")
    for kind in ("roc", "pr"):
        fig, ax = plt.subplots(figsize=(10, 6), layout="constrained")
        for label, _, color, style, _ in CONFIGS:
            pred = predictions[label]
            if kind == "roc":
                x, y, _ = roc_curve(pred.actual, pred.probability_canceled)
                value = roc_auc_score(pred.actual, pred.probability_canceled)
            else:
                y, x, _ = precision_recall_curve(pred.actual, pred.probability_canceled)
                value = average_precision_score(pred.actual, pred.probability_canceled)
            ax.plot(x, y, color=color, linestyle=style, linewidth=1.8,
                    label=f"{label}: {'AUC' if kind == 'roc' else 'AP'} {value:.4f}")
        if kind == "roc":
            ax.plot([0, 1], [0, 1], color="gray", linestyle=":", label="Random classifier")
            ax.set(xlabel="False positive rate", ylabel="True positive rate", title="Pooled OOF ROC curves")
        else:
            prevalence = next(iter(predictions.values())).actual.mean()
            ax.axhline(prevalence, color="gray", linestyle=":", label=f"Prevalence {prevalence:.4f}")
            ax.set(xlabel="Recall", ylabel="Precision", title="Pooled OOF precision-recall curves")
        ax.set(xlim=(0, 1), ylim=(0, 1.02))
        ax.legend(loc="center left", bbox_to_anchor=(1.02, .5), fontsize=9)
        ax.grid(alpha=.15)
        save(fig, "05_roc_curves.svg" if kind == "roc" else "06_precision_recall_curves.svg",
             "Pooled OOF diagnostics from selection folds; pooled AUC/AP differ from mean fold metrics. No final test data.")


def plot_searches(searches):
    fig, axes = plt.subplots(3, 2, figsize=(13, 12), layout="constrained")
    tables = []
    for ax, (label, search) in zip(axes.flat, searches.items()):
        scores = search.mean_test_score.to_numpy()
        x = np.arange(1, len(search) + 1)
        color = next(config[2] for config in CONFIGS if config[0] == label)
        ax.scatter(x, scores, s=15, color=color)
        best = int(scores.argmax())
        ax.scatter(x[best], scores[best], marker="*", s=170, color="#b87532", label=f"Best F1 {scores[best]:.4f}")
        ax.set(title=label, xlabel="Saved candidate row (local to this search)", ylabel="Mean validation F1", ylim=(0, 1.02))
        ax.legend()
        tables.append(search.assign(configuration=label, saved_candidate_row=x))
    for ax in list(axes.flat)[len(searches):]:
        ax.set_visible(False)
    save(fig, "07_search_scores.svg", "Actual saved searches; row order may be rank-sorted. Candidate indices are not equivalent across experiments.")
    pd.concat(tables, ignore_index=True).to_csv(OUTPUT / "search_scores.csv", index=False)


def main():
    table, predictions, searches, folds = load_results()
    if len(searches) != 5:
        raise ValueError("Expected five saved tuning searches")
    OUTPUT.mkdir(parents=True, exist_ok=True)
    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 10, "svg.fonttype": "none"})
    table.to_csv(OUTPUT / "all_metrics.csv", index=False)
    table.sort_values("val_f1_mean", ascending=False, kind="stable").to_csv(OUTPUT / "ranking.csv", index=False)
    folds.to_csv(OUTPUT / "fold_metrics.csv", index=False)
    plot_scores(table)
    plot_predictions(table, predictions)
    plot_searches(searches)
    (OUTPUT / "methodology.json").write_text(json.dumps({
        "configurations": len(table), "development_rows": 63329, "folds": 5, "std_ddof": 0,
        "positive_class": 1, "selection": "maximum mean fold F1", "test_data_used": False,
        "training_performed": False, "note": "Tuned curves reuse selection folds; not independent final test estimates."
    }, indent=2), encoding="utf-8")
    print(table[["configuration", "val_f1_mean", "val_f1_std", "f1_gap"]].to_string(index=False))
    print(f"Saved seven SVG figures and supporting CSVs to {OUTPUT}")


if __name__ == "__main__":
    main()
