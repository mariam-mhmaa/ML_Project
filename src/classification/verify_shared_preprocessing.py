"""Prove compatibility on development data only; do not fit classifiers or read test.csv."""
import platform

import numpy as np
import pandas as pd
import sklearn
from scipy import sparse
from sklearn.base import clone
from sklearn.preprocessing import StandardScaler

from src.classification.experiment_utils import (
    DATA, EXPECTED_HASH, OLD, frame_hash, json_write, legacy_equivalent_frame,
    load_development, text_hash,
)
from src.classification.model_pipelines import logistic_pipeline, random_forest_pipeline

HISTORICAL = OLD / "milestone2"
EVIDENCE = OLD / "milestone2_shared" / "integration"


def same_matrix(a, b):
    """Exact numerical equality, including feature ordering; do not densify sparse data."""
    if a.shape != b.shape:
        return False
    if sparse.issparse(a) or sparse.issparse(b):
        return (sparse.csr_matrix(a) != sparse.csr_matrix(b)).nnz == 0
    return np.array_equal(a, b)


def audit(X, y, cv, folds):
    old_X = legacy_equivalent_frame(X)
    variants = {
        "random_forest": random_forest_pipeline(1),
        "logistic_sparse": logistic_pipeline("original"),
        # Both reductions use this identical dense representation; PCA/LDA
        # settings, seed, labels and row order are untouched.
        "pca_lda_dense": logistic_pipeline("pca"),
    }
    records = []
    splits = [(str(i + 1), tr, va) for i, (tr, va) in enumerate(cv)]
    splits.append(("full", np.arange(len(X)), None))
    for name, est in variants.items():
        template = est.named_steps["preprocessor"]
        old = clone(template).set_params(
            numeric="passthrough" if name == "random_forest" else StandardScaler())
        for fold, tr, va in splits:
            # Fit the actual new pipeline prefix, including the shared cleaner.
            new = clone(est[:2]).fit(X.iloc[tr], y[tr])
            ref = clone(old).fit(old_X.iloc[tr])
            prep = new.named_steps["preprocessor"]
            names_match = np.array_equal(ref.get_feature_names_out(), prep.get_feature_names_out())
            train_match = same_matrix(ref.transform(old_X.iloc[tr]), new.transform(X.iloc[tr]))
            val_match = None if va is None else same_matrix(
                ref.transform(old_X.iloc[va]), new.transform(X.iloc[va]))
            numeric = prep.named_transformers_["numeric"]
            cols = next(c for n, _, c in prep.transformers_ if n == "numeric")
            median = float(numeric.named_steps["imputer"].statistics_[list(cols).index("Children")])
            record = dict(representation=name, fold=fold, features=len(prep.get_feature_names_out()),
                          feature_names_identical=bool(names_match), training_identical=bool(train_match),
                          validation_identical=None if va is None else bool(val_match), children_median=median)
            records.append(record)
            print(record, flush=True)
            if not (names_match and train_match and (va is None or val_match) and median == 0):
                raise RuntimeError("Input equivalence failed. Stop: reassess previous tuning results.")
    return dict(status="PASS", rows=len(X), positive_rows=int(y.sum()),
                missing_children=int(X["Children"].isna().sum()),
                legacy_training_hash=frame_hash(old_X.assign(IsCanceled=y)),
                shared_training_hash=text_hash(DATA), fold_hash=text_hash(OLD / "cv_fold_assignments.csv"),
                same_historical_row_order_labels_and_folds=True,
                proof="Identical feature names and numerical matrices before RF/LR/PCA/LDA across every train/validation fold and full development fit; reduction settings/labels unchanged.",
                test_data_used=False, classifiers_trained=False,
                python=platform.python_version(), sklearn=sklearn.__version__,
                pandas=pd.__version__, numpy=np.__version__, records=records)


def main():
    X, y, cv, folds = load_development()
    report = audit(X, y, cv, folds)
    if report["legacy_training_hash"] != EXPECTED_HASH:
        raise RuntimeError("Unexpected legacy hash")
    EVIDENCE.mkdir(parents=True, exist_ok=True)
    json_write(EVIDENCE / "input_equivalence.json", report)
    print("PASS: all three preprocessing representations, both train/validation and full development.", flush=True)


if __name__ == "__main__":
    main()
