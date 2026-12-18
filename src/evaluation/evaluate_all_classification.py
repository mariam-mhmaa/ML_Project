"""Inference-only evaluation of all eight frozen cancellation classifiers."""
import argparse

import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import (accuracy_score, precision_score, recall_score, f1_score,
    roc_auc_score, average_precision_score, confusion_matrix, roc_curve, precision_recall_curve)

from src.evaluation.freeze_models import (ROOT, cp, begin_evaluation, finish_evaluation,
                                         checksum, save_figure, metric_bars)

METRICS = {"accuracy": "Accuracy", "precision": "Precision", "recall": "Recall",
           "f1": "F1", "roc_auc": "ROC-AUC", "average_precision": "Average Precision"}


def figures(table, predictions, y, folder):
    fig, ax = plt.subplots(figsize=(12, 6), layout="constrained")
    metric_bars(ax, table, "test_f1", "Reserved test F1; gold outline = selected by CV")
    save_figure(fig, folder, "01_test_f1.svg")
    fig, axes = plt.subplots(2, 3, figsize=(20, 11), layout="constrained")
    for ax, (metric, label) in zip(axes.flat, METRICS.items()):
        metric_bars(ax, table, f"test_{metric}", f"Reserved test: {label}")
    save_figure(fig, folder, "02_test_metrics.svg")
    fig, ax = plt.subplots(figsize=(12, 6), layout="constrained")
    positions = np.arange(len(table))
    ax.barh(positions - .18, table.validation_f1, height=.36, color="#8391a2", label="Mean CV validation F1")
    ax.barh(positions + .18, table.test_f1, height=.36, color="#087e79", label="Single reserved test F1")
    ax.set(yticks=positions, yticklabels=table.model_name, xlim=(0, 1.05), title="Validation versus reserved test F1")
    ax.invert_yaxis()
    ax.legend()
    save_figure(fig, folder, "03_validation_vs_test.svg")
    matrices = [confusion_matrix(y, predictions[key][0], labels=[0, 1]) for key in table.model_id]
    maximum = max(matrix.max() for matrix in matrices)
    fig, axes = plt.subplots(2, 4, figsize=(18, 9), layout="constrained")
    for ax, name, matrix in zip(axes.flat, table.model_name, matrices):
        image = ax.imshow(matrix, cmap="Blues", vmin=0, vmax=maximum)
        for (r, c), value in np.ndenumerate(matrix):
            ax.text(c, r, f"{(('TN', 'FP'), ('FN', 'TP'))[r][c]}\n{value:,}", ha="center", va="center",
                    color="white" if value > maximum / 2 else "#203243")
        ax.set(title=name, xlabel="Predicted", ylabel="Actual", xticks=[0, 1], yticks=[0, 1])
    fig.suptitle("Reserved test confusion matrices: 0 = not canceled, 1 = canceled")
    fig.colorbar(image, ax=axes.ravel().tolist(), shrink=.65, label="Bookings (common scale)")
    save_figure(fig, folder, "04_test_confusion_matrices.svg")
    for kind in ("roc", "pr"):
        fig, ax = plt.subplots(figsize=(10, 6), layout="constrained")
        for row in table.itertuples():
            probability = predictions[row.model_id][1]
            color = "#087e79" if "Forest" in row.model_name else "#b87532" if "Tree" in row.model_name else "#386cb0"
            style = "--" if row.status == "baseline" else ":" if "pca" in row.model_id else "-." if "lda" in row.model_id else "-"
            if kind == "roc":
                x, vertical, _ = roc_curve(y, probability)
                value = row.test_roc_auc
            else:
                vertical, x, _ = precision_recall_curve(y, probability)
                value = row.test_average_precision
            ax.plot(x, vertical, color=color, linestyle=style, label=f"{row.model_name}: {'AUC' if kind == 'roc' else 'AP'} {value:.4f}")
        if kind == "roc":
            ax.plot([0, 1], [0, 1], ":", color="gray", label="Random classifier")
            ax.set(xlabel="False positive rate", ylabel="True positive rate", title="Reserved test ROC curves")
        else:
            ax.axhline(y.mean(), linestyle=":", color="gray", label=f"Prevalence {y.mean():.4f}")
            ax.set(xlabel="Recall", ylabel="Precision", title="Reserved test precision-recall curves (AP)")
        ax.set(xlim=(0, 1), ylim=(0, 1.02))
        ax.legend(loc="center left", bbox_to_anchor=(1.02, .5), fontsize=9)
        save_figure(fig, folder, "05_test_roc_curves.svg" if kind == "roc" else "06_test_precision_recall_curves.svg")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repeat", action="store_true", help="Repeat inference only with unchanged freeze/artifacts/test data")
    args = parser.parse_args()
    manifest, raw, output, metadata = begin_evaluation("classification", args.repeat)
    frame = cp.prepare_training_frame(raw)  # Deterministic rules only; does not fit anything.
    X, y = raw[cp.PREDICTOR_COLUMNS], frame.IsCanceled.to_numpy(dtype=int)
    if set(y) != {0, 1}:
        raise RuntimeError("Both cancellation classes are required for final ROC-AUC evaluation")
    rows, predictions = [], {}
    destination, plots = output / "test_predictions", output / "figures"
    destination.mkdir(exist_ok=True)
    plots.mkdir(exist_ok=True)
    for item in manifest["models"]:
        path = ROOT / item["artifact"]
        if checksum(path) != item["sha256"]:
            raise RuntimeError(f"Artifact changed: {item['id']}")
        model = joblib.load(path)
        pred, probabilities = np.asarray(model.predict(X)), np.asarray(model.predict_proba(X))
        if (pred.shape != (len(y),) or not np.isin(pred, [0, 1]).all()
                or probabilities.shape != (len(y), 2) or not np.isfinite(probabilities).all()
                or (probabilities < -1e-12).any() or (probabilities > 1 + 1e-12).any()
                or not np.allclose(probabilities.sum(axis=1), 1, rtol=0, atol=1e-10)):
            raise RuntimeError(f"Invalid predictions: {item['id']}")
        probability = probabilities[:, list(model.classes_).index(1)]
        tn, fp, fn, tp = confusion_matrix(y, pred, labels=[0, 1]).ravel()
        if tn + fp + fn + tp != len(y):
            raise RuntimeError("Confusion matrix population mismatch")
        metrics = dict(accuracy=accuracy_score(y, pred), precision=precision_score(y, pred, zero_division=0),
            recall=recall_score(y, pred, zero_division=0), f1=f1_score(y, pred, zero_division=0),
            roc_auc=roc_auc_score(y, probability), average_precision=average_precision_score(y, probability))
        rows.append(dict(model_id=item["id"], model_name=item["name"], status=item["status"],
            selected_by_validation=item["selected_by_validation"], **{f"validation_{k}": v for k, v in item["validation"].items()},
            **{f"test_{k}": v for k, v in metrics.items()}, tn=int(tn), fp=int(fp), fn=int(fn), tp=int(tp), test_records=len(y)))
        pd.DataFrame(dict(test_record_number=raw.index.to_numpy() + 1, actual=y, predicted=pred,
                          probability_canceled=probability)).to_csv(destination / f"{item['id']}.csv", index=False)
        predictions[item["id"]] = (pred, probability)
        del model
    table = pd.DataFrame(rows)
    table.to_csv(output / "test_results.csv", index=False)
    plt.rcParams.update({"svg.fonttype": "none", "font.size": 10})
    figures(table, predictions, y, plots)
    metadata["evaluated_model_ids"] = table.model_id.tolist()
    finish_evaluation("classification", metadata, len(y), "All shared test records; positive class IsCanceled=1; estimator.predict(); probability column from classes_.")
    print(table[["model_name", "selected_by_validation", "test_f1", "test_accuracy", "test_roc_auc"]].to_string(index=False))
    print(f"Saved final test evaluation to {output}; CV-selected model remains {manifest['selected_model_id']}.")


if __name__ == "__main__":
    main()
