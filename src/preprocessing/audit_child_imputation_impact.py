"""Compare old and new preprocessing on training data, without fitting models.

Run: python -m src.preprocessing.audit_child_imputation_impact
The reference reproduces the previous imputation rules. Exact transformed-input
and fold equivalence determines whether existing supervised scores need reruns.
The reserved test set is never opened.
"""

import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import sparse
from sklearn.base import clone
from sklearn.impute import SimpleImputer
from sklearn.model_selection import GroupKFold, StratifiedGroupKFold

from src.preprocessing.classification import preprocessing as classification
from src.preprocessing.regression import preprocessing as regression


ROOT = Path(__file__).resolve().parents[2]
OUTPUT = ROOT / "outputs/preprocessing/child_imputation_impact.json"


def identical(left, right):
    if left.shape != right.shape:
        return False
    if sparse.issparse(left) or sparse.issparse(right):
        return (sparse.csr_matrix(left) != sparse.csr_matrix(right)).nnz == 0
    return np.array_equal(left, right)


def compare_preprocessors(old, new, old_X, new_X, folds):
    rows = []
    for number, (train, validation) in enumerate(folds, 1):
        reference = clone(old).fit(old_X.iloc[train])
        revised = clone(new).fit(new_X.iloc[train])
        numeric_columns = next(columns for name, _, columns in revised.transformers_ if name == "numeric")
        rows.append({
            "fold": number,
            "training_representation_identical": bool(identical(
                reference.transform(old_X.iloc[train]), revised.transform(new_X.iloc[train])
            )),
            "validation_representation_identical": bool(identical(
                reference.transform(old_X.iloc[validation]), revised.transform(new_X.iloc[validation])
            )),
            "children_median": float(revised.named_transformers_["numeric"].named_steps["imputer"].statistics_[
                list(numeric_columns).index("Children")
            ]),
        })
        print(f"Verified fold {number}: {rows[-1]}", flush=True)
    reference = clone(old).fit(old_X)
    revised = clone(new).fit(new_X)
    full_training_identical = bool(identical(reference.transform(old_X), revised.transform(new_X)))
    return rows, full_training_identical


def main():
    raw = regression.load_training_frame()
    frame, _ = regression.prepare_training_frame(raw)
    reg_X = frame[regression.PREDICTOR_COLUMNS]
    reg_groups = reg_X.groupby(regression.PREDICTOR_COLUMNS, dropna=False, sort=False).ngroup()
    reg_folds = list(GroupKFold(n_splits=5, shuffle=True, random_state=42).split(reg_X, groups=reg_groups))
    old_reg = regression.build_preprocessor().set_params(
        numeric__imputer=SimpleImputer(strategy="median", add_indicator=True)
    )
    reg_rows, reg_full = compare_preprocessors(old_reg, regression.build_preprocessor(), reg_X, reg_X, reg_folds)

    class_frame = classification.prepare_training_frame(raw)
    class_X = class_frame[classification.PREDICTOR_COLUMNS]
    y = class_frame[classification.TARGET_COLUMN]
    old_class_X = class_X.copy()
    old_class_X["Children"] = old_class_X["Children"].fillna(0)
    old_groups = old_class_X.groupby(classification.PREDICTOR_COLUMNS, dropna=False, sort=False).ngroup()
    new_groups = class_X.groupby(classification.PREDICTOR_COLUMNS, dropna=False, sort=False).ngroup()
    splitter = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=42)
    old_folds = list(splitter.split(old_class_X, y, old_groups))
    new_folds = list(splitter.split(class_X, y, new_groups))
    same_folds = all(np.array_equal(a[1], b[1]) for a, b in zip(old_folds, new_folds))
    historical_folds = pd.read_csv(ROOT / "outputs/classification/cv_fold_assignments.csv").sort_values("row_index")
    assignment = np.empty(len(class_X), dtype=int)
    for fold, (_, validation) in enumerate(new_folds):
        assignment[validation] = fold
    matches_saved = bool(np.array_equal(assignment, historical_folds["fold"].to_numpy()))
    old_class = classification.build_preprocessor().set_params(numeric="passthrough")
    class_rows, class_full = compare_preprocessors(
        old_class, classification.build_preprocessor(), old_class_X, class_X, new_folds
    )

    report = {
        "policy": "Training median of Children, shared implementation; no new predictive features.",
        "training_input": "data/preprocessed/train.csv",
        "training_sha256": hashlib.sha256(regression.TRAIN_INPUT.read_bytes()).hexdigest(),
        "test_data_used": False,
        "models_trained": False,
        "regression": {"rows": len(reg_X), "folds": reg_rows, "full_training_representation_identical": reg_full},
        "classification": {
            "rows": len(class_X), "folds": class_rows,
            "old_and_new_fold_assignments_identical": bool(same_folds),
            "matches_saved_historical_fold_assignments": matches_saved,
            "full_training_representation_identical": class_full,
        },
        "source_sha256": {
            str(path.relative_to(ROOT)): hashlib.sha256(path.read_bytes()).hexdigest()
            for path in [ROOT / "src/preprocessing/shared.py", Path(regression.__file__), Path(classification.__file__)]
        },
    }
    reg_unchanged = reg_full and all(row["training_representation_identical"] and row["validation_representation_identical"] for row in reg_rows)
    class_unchanged = same_folds and matches_saved and class_full and all(row["training_representation_identical"] and row["validation_representation_identical"] for row in class_rows)
    report["supervised_full_rerun_needed_for_this_change"] = {
        "regression": not reg_unchanged, "classification": not class_unchanged,
    }
    OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    OUTPUT.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report["supervised_full_rerun_needed_for_this_change"], indent=2))
    print(f"Saved {OUTPUT.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
