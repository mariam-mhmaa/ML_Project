"""One-time refit of the two CV leaders. No holdout file or search is used."""
import ast
import csv
from pathlib import Path
import joblib
import numpy as np
from sklearn.ensemble import RandomForestRegressor
from src.preprocessing.regression import preprocessing as reg
from src.classification.experiment_utils import load_development
from src.classification.refit_frozen import build_candidate, candidates

ROOT = Path(__file__).resolve().parent
STORE = ROOT / "artifacts/gui"
RANK = ROOT / "outputs/supervised_comparison"


def ranking(task):
    with (RANK / task / "ranking.csv").open(encoding="utf-8-sig") as f:
        return list(csv.DictReader(f))


def leaders():
    rows = [min(ranking("regression"), key=lambda r: float(r["rmse"])),
            max(ranking("classification"), key=lambda r: float(r["val_f1_mean"]))]
    if any(r["configuration"] != "Random Forest tuned" for r in rows):
        raise RuntimeError("Review model selection against updated CV results.")
    return rows


def fit(task):
    best_reg, best_cls = leaders()
    if task == "classification":
        config = candidates()["rf_tuned"]
        if abs(float(best_cls["val_f1_mean"]) - config["validation_f1"]) > 1e-8:
            raise ValueError("Classifier does not match the ranking")
        pipeline = build_candidate("rf_tuned", config, 3)
        X, y, _, _ = load_development()
    else:
        data, _ = reg.prepare_training_frame(reg.load_training_frame())
        X, y = data[reg.PREDICTOR_COLUMNS], data[reg.TARGET_COLUMN]
        estimator = RandomForestRegressor(random_state=reg.RANDOM_STATE, n_jobs=3)
        pipeline = reg.build_modeling_pipeline(estimator)
        pipeline.set_params(**ast.literal_eval(best_reg["settings"]))
    print("Fitting", task, len(X), flush=True)
    pipeline.fit(X, y)
    test = X.iloc[:3]
    expected = pipeline.predict(test)
    STORE.mkdir(parents=True, exist_ok=True)
    path = STORE / (task + ".joblib")
    tmp = path.with_suffix(".partial.joblib")
    joblib.dump({"pipeline": pipeline, "ranking": leaders(), "rows": len(X)}, tmp, compress=3)
    loaded = joblib.load(tmp)["pipeline"]
    np.testing.assert_allclose(loaded.predict(test), expected)
    tmp.replace(path)
    print("Reload verified", path, flush=True)


if __name__ == "__main__":
    for name in ("classification", "regression"):
        fit(name)
