"""Inference-only evaluation of seven frozen ADR regression configurations."""
import argparse

import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

from src.evaluation.freeze_models import (ROOT, rp, begin_evaluation, finish_evaluation,
                                         checksum, save_figure, metric_bars)


def figures(table, predictions, y, folder):
    fig, ax = plt.subplots(figsize=(12, 6), layout="constrained")
    metric_bars(ax, table, "test_rmse", "Reserved test RMSE (lower better); gold outline = selected by CV")
    save_figure(fig, folder, "01_test_rmse.svg")
    fig, axes = plt.subplots(2, 2, figsize=(16, 10), layout="constrained")
    for ax, metric in zip(axes.flat, ("mae", "mse", "rmse", "r2")):
        metric_bars(ax, table, f"test_{metric}", f"Reserved test {metric.upper()} ({'higher' if metric == 'r2' else 'lower'} is better)")
    save_figure(fig, folder, "02_test_metrics.svg")
    fig, ax = plt.subplots(figsize=(12, 6), layout="constrained")
    positions = np.arange(len(table))
    ax.barh(positions - .18, table.validation_rmse, height=.36, color="#8391a2", label="Mean CV validation RMSE")
    ax.barh(positions + .18, table.test_rmse, height=.36, color="#087e79", label="Single reserved test RMSE")
    ax.set(yticks=positions, yticklabels=table.model_name, title="Validation versus reserved test RMSE", xlabel="RMSE (ADR units)")
    ax.invert_yaxis()
    ax.legend()
    save_figure(fig, folder, "03_validation_vs_test.svg")
    fig, ax = plt.subplots(figsize=(10, 6), layout="constrained")
    indexed = table.set_index("model_id")
    for i, (family, label, color) in enumerate((("ridge", "Ridge", "#386cb0"), ("rf", "Random Forest", "#087e79"), ("dt", "Decision Tree", "#b87532"))):
        baseline, tuned = indexed.loc[f"{family}_baseline", "test_rmse"], indexed.loc[f"{family}_tuned", "test_rmse"]
        ax.bar(i - .18, baseline, width=.36, color=color, hatch="//", alpha=.6, label="Baseline" if i == 0 else None)
        ax.bar(i + .18, tuned, width=.36, color=color, label="Tuned" if i == 0 else None)
        for x, value in ((i - .18, baseline), (i + .18, tuned)):
            ax.annotate(f"{value:.4f}", (x, value), xytext=(0, 4), textcoords="offset points", ha="center")
        difference = baseline - tuned
        percent = 100 * difference / baseline if baseline else float("nan")
        ax.text(i, max(baseline, tuned) * 1.17, f"Reduction {difference:.4f}\n({percent:+.2f}%)", ha="center")
    ax.set(xticks=range(3), xticklabels=["Ridge", "Random Forest", "Decision Tree"],
           ylabel="Test RMSE (lower better)", title="Reserved test: baseline versus fixed tuned models")
    ax.set_ylim(0, table.test_rmse.max() * 1.5)
    ax.legend()
    save_figure(fig, folder, "04_test_baseline_vs_tuned.svg")
    fig, axes = plt.subplots(2, 4, figsize=(18, 9), layout="constrained", sharex=True, sharey=True)
    residuals = {key: y - prediction for key, prediction in predictions.items()}
    low, high = min(v.min() for v in residuals.values()), max(v.max() for v in residuals.values())
    if low == high:
        low, high = low - .5, high + .5
    bins = np.linspace(low, high, 61)
    for ax, row in zip(axes.flat, table.itertuples()):
        ax.hist(residuals[row.model_id], bins=bins, color="#386cb0")
        ax.axvline(0, linestyle=":", color="#b87532")
        ax.set(title=row.model_name, xlabel="Actual ADR - predicted ADR", ylabel="Bookings")
    axes.flat[-1].set_visible(False)
    fig.suptitle("Reserved test residuals: identical bins and shared scales")
    save_figure(fig, folder, "05_test_prediction_errors.svg")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repeat", action="store_true", help="Repeat inference only with unchanged freeze/artifacts/test data")
    args = parser.parse_args()
    manifest, raw, output, metadata = begin_evaluation("regression", args.repeat)
    frame, exclusions = rp.prepare_training_frame(raw)  # Existing deterministic eligibility/target rules.
    X, y = raw.loc[frame.index, rp.PREDICTOR_COLUMNS], frame.ADR.to_numpy()
    if len(y) < 2:
        raise RuntimeError("Insufficient eligible regression test records")
    destination, plots = output / "test_predictions", output / "figures"
    destination.mkdir(exist_ok=True)
    plots.mkdir(exist_ok=True)
    exclusions.rename(columns={"shared_train_record_number": "test_record_number"}).to_csv(output / "test_exclusions.csv", index=False)
    rows, predictions = [], {}
    for item in manifest["models"]:
        path = ROOT / item["artifact"]
        if checksum(path) != item["sha256"]:
            raise RuntimeError(f"Artifact changed: {item['id']}")
        model = joblib.load(path)
        predicted = np.asarray(model.predict(X))
        if predicted.shape != (len(y),) or not np.isfinite(predicted).all():
            raise RuntimeError(f"Invalid predictions: {item['id']}")
        mse = mean_squared_error(y, predicted)
        rows.append(dict(model_id=item["id"], model_name=item["name"], status=item["status"],
            selected_by_validation=item["selected_by_validation"], **{f"validation_{k}": v for k, v in item["validation"].items()},
            test_mae=mean_absolute_error(y, predicted), test_mse=mse, test_rmse=float(np.sqrt(mse)),
            test_r2=r2_score(y, predicted), test_records=len(y)))
        pd.DataFrame(dict(test_record_number=frame.index.to_numpy() + 1, actual_adr=y, predicted_adr=predicted,
                          residual_actual_minus_predicted=y - predicted)).to_csv(destination / f"{item['id']}.csv", index=False)
        predictions[item["id"]] = predicted
        del model
    table = pd.DataFrame(rows)
    table.to_csv(output / "test_results.csv", index=False)
    plt.rcParams.update({"svg.fonttype": "none", "font.size": 10})
    figures(table, predictions, y, plots)
    metadata.update(evaluated_model_ids=table.model_id.tolist(), excluded_test_records=len(exclusions))
    finish_evaluation("regression", metadata, len(y), "Existing positive-booked-night eligibility; original ADR units; no clipping; residual=actual-predicted.")
    print(table[["model_name", "selected_by_validation", "test_mae", "test_rmse", "test_r2"]].to_string(index=False))
    print(f"Saved final test evaluation to {output}; CV-selected model remains {manifest['selected_model_id']}.")


if __name__ == "__main__":
    main()
