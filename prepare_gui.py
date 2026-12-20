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
# --- Where we read scores and save models ---
#We keep the trained pipelines here so opening the GUI does not train them again
STORE = ROOT / "artifacts/gui"
RANK = ROOT / "outputs/supervised_comparison"


# --- Read a task's ranking table ---
def ranking(task):
    #DictReader lets us read each value by the column name in the ranking file
    with (RANK / task / "ranking.csv").open(encoding="utf-8-sig") as f:
        return list(csv.DictReader(f))


# --- Pick the two models using validation scores ---
def leaders():
    #We want the smallest room price error and the highest cancellation F1 across validation folds
    rows = [min(ranking("regression"), key=lambda r: float(r["rmse"])),
            max(ranking("classification"), key=lambda r: float(r["val_f1_mean"]))]
    #If another model wins we need to review the settings before saving a replacement
    if any(r["configuration"] != "Random Forest tuned" for r in rows):
        raise RuntimeError("Review model selection against updated CV results.")
    return rows


# --- Prepare the selected model for training ---
def fit(task):
    best_reg, best_cls = leaders()
    #For cancellation we reuse the team's tuned Random Forest settings
    if task == "classification":
        config = candidates()["rf_tuned"]
        #We check the saved F1 matches the one used to choose the classifier
        if abs(float(best_cls["val_f1_mean"]) - config["validation_f1"]) > 1e-8:
            raise ValueError("Classifier does not match the ranking")
        pipeline = build_candidate("rf_tuned", config, 3)
        X, y, _, _ = load_development()
    else:
        # --- Set up the room rate model ---
        #For the room rate we prepare the training rows using the regression team's steps
        data, _ = reg.prepare_training_frame(reg.load_training_frame())
        #X contains the booking details and y contains the actual room rates for training
        X, y = data[reg.PREDICTOR_COLUMNS], data[reg.TARGET_COLUMN]
        estimator = RandomForestRegressor(random_state=reg.RANDOM_STATE, n_jobs=3)
        pipeline = reg.build_modeling_pipeline(estimator)
        #We read the winning settings from the table instead of searching for them again
        pipeline.set_params(**ast.literal_eval(best_reg["settings"]))
    print("Fitting", task, len(X), flush=True)
    # --- Train the model ---
    #We fit the selected pipeline once on the available development data
    pipeline.fit(X, y)
    #These 3 training rows only check saving and loading. They do not measure test performance
    test = X.iloc[:3]
    expected = pipeline.predict(test)
    STORE.mkdir(parents=True, exist_ok=True)
    path = STORE / (task + ".joblib")
    # --- Save and reload the model ---
    #We save to a temporary file first so we can check it before replacing the old model
    tmp = path.with_suffix(".partial.joblib")
    joblib.dump({"pipeline": pipeline, "ranking": leaders(), "rows": len(X)}, tmp, compress=3)
    loaded = joblib.load(tmp)["pipeline"]
    #The same 3 bookings should give the same answers after we load the file again
    np.testing.assert_allclose(loaded.predict(test), expected)
    tmp.replace(path)
    print("Reload verified", path, flush=True)


if __name__ == "__main__":
    #We save one pipeline for each prediction the TA can try
    for name in ("classification", "regression"):
        fit(name)
