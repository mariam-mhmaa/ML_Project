"""Refit six frozen Member 2 configurations, without a hyperparameter search or test data."""
import argparse
import hashlib
import json
import platform
from importlib.metadata import version
from pathlib import Path
import time

import joblib
import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.metrics import f1_score

from src.classification.experiment_utils import (
    ROOT, DATA, OLD, EXPECTED_HASH, EXPECTED_FOLD_HASH, artifact_dir, json_write,
    load_development, positive_prob, text_hash,
)
from src.classification.model_pipelines import logistic_pipeline, random_forest_pipeline
from src.classification.verify_shared_preprocessing import EVIDENCE, HISTORICAL, audit

EXPERIMENTS = {
    "rf_baseline": "random_forest/baseline",
    "rf_tuned": "random_forest/tuned",
    "lr_baseline": "logistic_regression/baseline",
    "lr_tuned": "logistic_regression/tuned",
    "lr_pca": "dimensionality_reduction/pca",
    "lr_lda": "dimensionality_reduction/lda",
}
FREEZE = HISTORICAL / "comparison/development_freeze.json"


def file_hash(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def pinned_versions():
    versions = {}
    for line in (ROOT / "requirements.txt").read_text().splitlines():
        package, expected = line.split("==")
        actual = version(package)
        if actual != expected:
            raise RuntimeError(f"{package}=={expected} required, found {actual}. Use the original pinned environment.")
        versions[package] = actual
    return versions


def source_hashes():
    paths = [Path(__file__), ROOT / "src/classification/model_pipelines.py",
             ROOT / "src/classification/experiment_utils.py",
             ROOT / "src/classification/verify_shared_preprocessing.py",
             ROOT / "src/preprocessing/classification/preprocessing.py",
             ROOT / "src/preprocessing/shared.py"]
    return {p.relative_to(ROOT).as_posix(): text_hash(p) for p in paths}


def candidates():
    freeze = json.loads(FREEZE.read_text(encoding="utf-8"))
    if freeze["normalized_data_sha256"] != EXPECTED_HASH or freeze["normalized_fold_sha256"] != EXPECTED_FOLD_HASH:
        raise RuntimeError("Frozen provenance differs from historical data/folds.")
    records = {c["id"]: c for c in freeze["candidates"]}
    if set(records) != set(EXPERIMENTS):
        raise RuntimeError("Unexpected frozen candidate list")
    for key, candidate in records.items():
        folder = HISTORICAL / EXPERIMENTS[key]
        meta = json.loads((folder / "metadata.json").read_text(encoding="utf-8"))
        if meta["data_hash"] != EXPECTED_HASH or meta["fold_hash"] != EXPECTED_FOLD_HASH:
            raise RuntimeError(f"Historical provenance mismatch: {key}")
        if not np.isclose(meta["summary"]["val_f1_mean"], candidate["validation_f1"], rtol=0, atol=1e-12):
            raise RuntimeError(f"Frozen F1 mismatch: {key}")
        if any(meta["model_params"].get(name) != val for name, val in candidate["params"].items()):
            raise RuntimeError(f"Frozen model parameters differ: {key}")
        if key == "lr_pca" and meta["search"]["best_params"]["reduction__n_components"] != candidate["components"]:
            raise RuntimeError("Frozen PCA component count differs")
    return records


def build_candidate(key, config, jobs):
    if key.startswith("rf"):
        est = random_forest_pipeline(jobs)
    else:
        est = logistic_pipeline(config.get("representation", "original"))
    est.set_params(**{f"model__{k}": v for k, v in config["params"].items()})
    if key == "lr_pca":
        est.set_params(reduction__n_components=config["components"])
    return est


def verify_cv(est, key, X, y, cv, folds, expected):
    """Replay only the selected five-fold fits, comparing predictions and F1."""
    historical = pd.read_csv(HISTORICAL / EXPERIMENTS[key] / "oof_predictions.csv")
    if not (np.array_equal(historical["row_index"], np.arange(len(X))) and
            np.array_equal(historical["actual"], y) and np.array_equal(historical["fold"], folds)):
        raise RuntimeError(f"Historical OOF row/label/fold mismatch: {key}")
    predicted = np.full(len(X), -1, dtype=int)
    probs = np.full(len(X), np.nan)
    scores = []
    for i, (tr, va) in enumerate(cv):
        model = clone(est).fit(X.iloc[tr], y[tr])
        predicted[va] = model.predict(X.iloc[va])
        probs[va] = positive_prob(model, X.iloc[va])
        scores.append(float(f1_score(y[va], predicted[va])))
        print(f"{key} fold {i+1}: F1={scores[-1]:.6f}", flush=True)
    same = bool(np.array_equal(predicted, historical["predicted"]))
    mean = float(np.mean(scores))
    record = dict(f1_by_fold=scores, mean_f1=mean, historical_f1=expected,
                  population_std=float(np.std(scores, ddof=0)),
                  all_classes_identical=same,
                  max_probability_absolute_difference=float(np.max(np.abs(probs - historical["probability_canceled"]))),
                  changed_predictions=int(np.count_nonzero(predicted != historical["predicted"])))
    # Cross-platform solvers may differ numerically, so require exact class labels
    # and F1 (up to CSV-roundtrip error); allow only very small probability drift.
    if (not same or not np.isclose(mean, expected, rtol=0, atol=1e-12)
            or record['max_probability_absolute_difference'] > 1e-7):
        print(json.dumps(record, indent=2), flush=True)
        raise RuntimeError(f"{key}: historical CV predictions differ. Stop and investigate, do not tune.")
    return record


def verify_refit_manifest():
    """Holdout gate. Refuse stale, partial, or incompatible artifacts."""
    versions = pinned_versions()
    manifest = json.loads((EVIDENCE / "refit_manifest.json").read_text(encoding="utf-8"))
    if (manifest.get("status") != "PASS" or manifest.get("test_data_used") is not False
            or manifest.get("shared_training_hash") != text_hash(DATA)
            or manifest.get("fold_hash") != text_hash(OLD / "cv_fold_assignments.csv")
            or manifest.get("freeze_hash") != text_hash(FREEZE)
            or manifest.get("source_hashes") != source_hashes()
            or manifest.get("versions") != versions):
        raise RuntimeError("Refit manifest is stale or incomplete. Run refit_frozen first.")
    if set(manifest["artifacts"]) != set(EXPERIMENTS):
        raise RuntimeError("Incomplete artifact manifest")
    for key, item in manifest["artifacts"].items():
        if file_hash(artifact_dir(False) / f"{key}.joblib") != item["sha256"]:
            raise RuntimeError(f"Artifact hash mismatch: {key}")
    return manifest


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--jobs", type=int, default=-1)
    args = parser.parse_args()
    versions = pinned_versions()
    frozen = candidates()
    X, y, cv, folds = load_development()
    EVIDENCE.mkdir(parents=True, exist_ok=True)
    dest = artifact_dir(False)
    dest.mkdir(parents=True, exist_ok=True)
    manifest_path = EVIDENCE / "refit_manifest.json"
    # Fail closed: do not leave an earlier successful manifest while updating artifacts.
    manifest_path.unlink(missing_ok=True)
    report = audit(X, y, cv, folds)
    json_write(EVIDENCE / "input_equivalence.json", report)
    manifest = dict(status="PASS", test_data_used=False, search_performed=False,
                    selected_member2_candidate="rf_tuned", versions=versions,
                    python=platform.python_version(), shared_training_hash=text_hash(DATA),
                    legacy_training_hash=EXPECTED_HASH, fold_hash=EXPECTED_FOLD_HASH,
                    freeze_hash=text_hash(FREEZE), source_hashes=source_hashes(), artifacts={})
    for key, candidate in frozen.items():
        est = build_candidate(key, candidate, args.jobs)
        cv_result = verify_cv(est, key, X, y, cv, folds, candidate["validation_f1"])
        start = time.perf_counter()
        full = clone(est).fit(X, y)
        seconds = time.perf_counter() - start
        p = dest / f"{key}.joblib"
        tmp = p.with_suffix(".tmp.joblib")
        joblib.dump(full, tmp, compress=3)
        # Include the actual missing-Children rows as well as an ordinary row.
        sample = X.iloc[np.r_[0:25, np.flatnonzero(X.Children.isna().to_numpy())]].copy()
        restored = joblib.load(tmp)
        np.testing.assert_array_equal(full.predict(sample), restored.predict(sample))
        np.testing.assert_allclose(positive_prob(full, sample), positive_prob(restored, sample), rtol=0, atol=1e-12)
        tmp.replace(p)
        manifest["artifacts"][key] = dict(sha256=file_hash(p), full_fit_seconds=seconds,
                                          cv_verification=cv_result, reload_check=True)
        print(f"{key}: verified frozen CV, refit and reloaded; {seconds:.2f}s full fit", flush=True)
    json_write(manifest_path, manifest)
    verify_refit_manifest()
    print("PASS: six frozen artifacts verified; no search or final test evaluation.", flush=True)


if __name__ == "__main__":
    main()
