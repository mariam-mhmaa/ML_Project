"""Freeze development-selected pipelines. This script never opens the reserved test set."""
import argparse
import ast
from datetime import datetime, timezone
import hashlib
from importlib.metadata import version
import json
from pathlib import Path
import platform
import shutil
import subprocess
from uuid import uuid4

import joblib
import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.decomposition import PCA
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import Ridge
from sklearn.tree import DecisionTreeRegressor
from sklearn.utils.validation import check_is_fitted

from src.preprocessing.classification import preprocessing as cp
from src.preprocessing.regression import preprocessing as rp

ROOT = Path(__file__).resolve().parents[2]
BASE = ROOT / "outputs/evaluation/supervised"
FROZEN = BASE / "frozen_models"
TRAIN = ROOT / "data/preprocessed/train.csv"
# Packaging-only migration from the original freeze script; never waive changes
# to training, preprocessing, evaluation, data, or software fingerprints.
PREVIOUS_FREEZE_SOURCE_SHA256 = "44ea5f7b295c114863cbc3d555cdcb8fec8da58f8b57df5de4cc49340aae52dd"
IDS = {
    "classification": ["rf_baseline", "rf_tuned", "lr_baseline", "lr_tuned", "dt_baseline", "dt_tuned", "lr_pca", "lr_lda"],
    "regression": ["ridge_baseline", "ridge_tuned", "rf_baseline", "rf_tuned", "dt_baseline", "dt_tuned", "ridge_pca"],
}
TREE_HASHES = {
    "classification/dt_baseline": "7a760a25c16e5ab67dee85461bee2525e4e54318905bccdc5b7ba964dee8c7de",
    "classification/dt_tuned": "0be01d179a2ef4c896dbbbe12509ddde678feef1e994bb23e2f19301653d80f4",
    "regression/dt_baseline": "30fe18f46e9f6716de293629365354a935e86f8ed6bf51609430e63138a1a5bb",
    "regression/dt_tuned": "4a24328dc4ed293a953f7dbc7887f433790e22352785fda8f8689f74baf76295",
}


def timestamp():
    return datetime.now(timezone.utc).isoformat()


def checksum(path):
    with Path(path).open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def text_checksum(path):
    return hashlib.sha256(Path(path).read_text(encoding="utf-8").encode("utf-8")).hexdigest()


def read_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def write_json(path, data):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(".tmp.json")
    temporary.write_text(json.dumps(data, indent=2, default=str, allow_nan=False), encoding="utf-8")
    temporary.replace(path)


def software():
    result = {p: version(p) for p in ("scikit-learn", "pandas", "numpy", "joblib", "matplotlib")}
    for line in (ROOT / "requirements.txt").read_text().splitlines():
        if "==" in line and not line.lstrip().startswith("#"):
            package, expected = line.strip().split("==")
            if version(package) != expected:
                raise RuntimeError(f"Install requirements.txt first: expected {package}=={expected}")
    return {"python": platform.python_version(), **result}


def sources():
    paths = list((ROOT / "src/evaluation").glob("*.py"))
    paths += [ROOT / p for p in (
        "src/classification/model_pipelines.py", "src/classification/refit_frozen.py",
        "src/classification/train_decision_tree.py", "src/classification/experiment_utils.py",
        "src/preprocessing/classification/preprocessing.py", "src/preprocessing/regression/preprocessing.py",
        "src/preprocessing/shared.py", "src/regression/compare_all_regression.py", "requirements.txt")]
    return {p.relative_to(ROOT).as_posix(): checksum(p) for p in paths}


def signature(pipeline):
    model = clone(pipeline)
    if "model__n_jobs" in model.get_params():
        model.set_params(model__n_jobs=1)  # Worker counts do not change learning settings.
    return joblib.hash(model)


def check_pipeline(model, schema, expected_signature):
    if signature(model) != expected_signature:
        raise RuntimeError("Pipeline preprocessing or parameters do not match the frozen configuration")
    if list(model.feature_names_in_) != schema:
        raise RuntimeError("Artifact input schema differs from the frozen predictors")
    check_is_fitted(model.named_steps["preprocessor"])
    check_is_fitted(model.named_steps["model"])
    for name in ("reduction", "pca"):
        step = model.named_steps.get(name)
        if step is not None and not isinstance(step, str):
            check_is_fitted(step)


def hashes_match(mapping):
    return bool(mapping) and all(
        (ROOT / key.replace("\\", "/")).exists()
        and value in {checksum(ROOT / key.replace("\\", "/")), text_checksum(ROOT / key.replace("\\", "/"))}
        for key, value in mapping.items())


def configurations(jobs):
    """Reconstruct existing settings, not a search; reuse original pipeline factories."""
    from src.classification.refit_frozen import candidates, build_candidate, EXPERIMENTS
    from src.classification.train_decision_tree import build_tree_pipeline
    from src.regression.compare_all_regression import load_results
    items = {"classification": [], "regression": []}
    old = ROOT / "outputs/classification/milestone2"
    for key, config in candidates().items():
        folder = old / EXPERIMENTS[key]
        meta = read_json(folder / "metadata.json")
        pipeline = build_candidate(key, config, jobs)
        if "model__n_jobs" in pipeline.get_params():
            pipeline.set_params(model__n_jobs=jobs)
        items["classification"].append((key, meta["summary"]["experiment"], folder, pipeline))
    for status in ("baseline", "tuned"):
        folder = ROOT / "outputs/classification/milestone2_shared/decision_tree" / status
        meta = read_json(folder / "metadata.json")
        pipeline = build_tree_pipeline().set_params(**{f"model__{k}": v for k, v in meta["model_params"].items()})
        items["classification"].append((f"dt_{status}", f"Decision Tree {status}", folder, pipeline))
    specs = []
    for key, label, folder, pipeline in items["classification"]:
        folds = pd.read_csv(folder / "fold_metrics.csv")
        summary = pd.read_csv(folder / "summary.csv").iloc[0]
        if len(folds) != 5 or folds.fold.nunique() != 5:
            raise ValueError(f"{key}: expected five recorded folds")
        metrics = {}
        for metric in ("accuracy", "precision", "recall", "f1", "roc_auc", "average_precision"):
            values = folds[f"val_{metric}"].to_numpy(dtype=float)
            if (not np.isfinite(values).all() or (values < 0).any() or (values > 1).any()
                    or not np.isclose(values.mean(), summary[f"val_{metric}_mean"], atol=1e-10, rtol=0)):
                raise ValueError(f"{key}: inconsistent recorded validation {metric}")
            metrics[metric], metrics[f"{metric}_std"] = float(values.mean()), float(values.std(ddof=0))
        specs.append(dict(task="classification", id=key, name=label, pipeline=pipeline, cv=metrics,
                          experiment=str(folder.relative_to(ROOT)), representation=read_json(folder / "metadata.json")["representation"]))
    table, _ = load_results()  # Reads saved search scores only; no fitting or plotting.
    for _, row in table.iterrows():
        family = {"random_forest": "rf", "decision_tree": "dt", "ridge": "ridge"}[row.model]
        key = "ridge_pca" if row.features == "pca" else f"{family}_{row.status}"
        estimator = (Ridge() if family == "ridge" else RandomForestRegressor(random_state=42, n_jobs=jobs)
                     if family == "rf" else DecisionTreeRegressor(random_state=42))
        pipeline = rp.build_modeling_pipeline(estimator)
        if row.features == "pca":
            pipeline.steps.insert(-1, ("pca", PCA(svd_solver="covariance_eigh")))
        pipeline.set_params(**ast.literal_eval(row.settings))
        specs.append(dict(task="regression", id=key, name=row.configuration, pipeline=pipeline,
                          cv={m: float(row[m]) for m in ("mae", "mse", "rmse", "r2", "rmse_std")},
                          experiment=row.source, representation=row.features))
    return sorted(specs, key=lambda s: (s["task"], IDS[s["task"]].index(s["id"])))


def historical_artifact(spec, data_hash):
    """Return a path only with full-development provenance and matching checksums."""
    task, key = spec["task"], spec["id"]
    if task == "classification":
        path = ROOT / "artifacts/classification/milestone2_shared" / f"{key}.joblib"
        if not path.exists():
            return None
        if key.startswith("dt_"):
            record = read_json(ROOT / "outputs/classification/milestone2_shared/decision_tree/run_manifest.json")
            valid = (record.get("status") == "complete" and record.get("training_rows") == 63329
                     and record.get("data_sha256") == data_hash and hashes_match(record.get("source_sha256", {})))
            expected = record.get("inference_checks", {}).get(key[3:], {}).get("artifact_sha256")
        else:
            record = read_json(ROOT / "outputs/classification/milestone2_shared/integration/refit_manifest.json")
            valid = (record.get("status") == "PASS" and record.get("test_data_used") is False
                     and record.get("shared_training_hash") == text_checksum(TRAIN)
                     and hashes_match(record.get("source_hashes", {}))
                     and record.get("artifacts", {}).get(key, {}).get("reload_check") is True)
            expected = record.get("artifacts", {}).get(key, {}).get("sha256")
    elif key.startswith("dt_"):
        path = ROOT / "artifacts/regression" / f"decision_tree_{key[3:]}_pipeline.joblib"
        if not path.exists():
            return None
        record = read_json(ROOT / "outputs/regression/decision_tree/experiment_metadata.json")
        valid = (record.get("eligible_training_rows") == 63125 and record.get("input", {}).get("sha256") == data_hash
                 and record.get("test_data_used") is False and hashes_match(record.get("source_sha256", {}))
                 and record.get("artifact_reload_checks", {}).get(key[3:], {}).get("predictions_match") is True)
        expected = TREE_HASHES[f"{task}/{key}"]  # Supplied, previously verified artifact identity.
    else:
        return None  # Old Ridge/RF files have no artifact-bound full-development receipt.
    recorded_versions = record.get("versions", record.get("packages", {}))
    valid = valid and all(recorded_versions.get(p) == version(p) for p in ("scikit-learn", "pandas", "numpy", "joblib"))
    return path if valid and expected == checksum(path) else None


def store_verified_copy(path, task, key, fingerprint, records, data_hash, source_hashes, versions):
    """Package a verified fitted file and receipt; never fit or alter the model."""
    identity = joblib.hash((task, fingerprint, data_hash, source_hashes, versions))
    store = ROOT / "artifacts" / task / "frozen_supervised"
    store.mkdir(parents=True, exist_ok=True)
    destination = store / f"{key}_{identity}.joblib"
    expected = checksum(path)
    if destination.exists() and checksum(destination) != expected:
        destination = store / f"{key}_{identity}_{uuid4().hex}.joblib"
    if destination.resolve() != path.resolve() and not destination.exists():
        temporary = destination.with_suffix(".tmp.joblib")
        shutil.copy2(path, temporary)
        if checksum(temporary) != expected:
            temporary.unlink()
            raise RuntimeError(f"{task}/{key}: copied artifact checksum mismatch")
        temporary.replace(destination)
    if checksum(destination) != expected:
        raise RuntimeError(f"{task}/{key}: packaged artifact checksum mismatch")
    write_json(destination.with_suffix(".json"), dict(
        identity=identity, records=records, sha256=expected, full_development_fit=True,
        development_sha256=data_hash, source_sha256=source_hashes, software=versions,
        provenance="Byte-identical copy of an existing verified full-development artifact",
        copied_from=path.relative_to(ROOT).as_posix(), timestamp=timestamp()))
    return destination


def package_decision_trees():
    """Update only the four tree entries in an existing complete freeze. No fitting."""
    manifests = verify_freeze(check_objects=False, packaging_only=True)
    initial = {task: checksum(FROZEN / f"{task}_manifest.json") for task in IDS}
    current_sources = sources()
    for task, manifest in manifests.items():
        copied = []
        for item in manifest["models"]:
            if item["id"] not in ("dt_baseline", "dt_tuned"):
                continue
            original = ROOT / item["artifact"]
            model = joblib.load(original)
            check_pipeline(model, item["predictors"], item["pipeline_signature"])
            if task == "classification" and list(model.classes_) != [0, 1]:
                raise RuntimeError("Classification artifact must expose classes [0, 1]")
            del model
            path = store_verified_copy(original, task, item["id"], item["pipeline_signature"],
                item["development_records"], manifest["development_sha256"], current_sources, manifest["software"])
            if checksum(path) != item["sha256"]:
                raise RuntimeError("Packaging changed the frozen model bytes")
            item.update(artifact=path.relative_to(ROOT).as_posix(), action="copied",
                        provenance=f"Verified frozen artifact copied without retraining from {item['artifact']}")
            copied.append(item["id"])
            print(f"{task}/{item['id']}: copied; {path.relative_to(ROOT)}", flush=True)
        if len(copied) != 2:
            raise RuntimeError(f"Expected two frozen decision trees for {task}")
        manifest.setdefault("packaging_updates", []).append(dict(
            timestamp=timestamp(), model_ids=copied, retrained=False,
            previous_freeze_script_sha256=manifest["source_sha256"]["src/evaluation/freeze_models.py"],
            description="Uniform artifact paths and receipts; model bytes, CV scores and selections unchanged"))
        manifest["source_sha256"] = current_sources
    # Recheck original manifests/artifacts and all other sources before publishing.
    verify_freeze(check_objects=False, packaging_only=True)
    if sources() != current_sources or any(
            checksum(FROZEN / f"{task}_manifest.json") != value for task, value in initial.items()):
        raise RuntimeError("Sources or manifests changed during packaging")
    for task, manifest in manifests.items():
        write_json(FROZEN / f"{task}_manifest.json", manifest)
    print("Packaged all four decision trees. Other model files and CV selections are unchanged; no models were trained.")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--jobs", type=int, default=2, help="Random Forest fit workers")
    parser.add_argument("--replace", action="store_true", help="Explicitly replace a freeze BEFORE any final evaluation")
    parser.add_argument("--only-decision-trees", action="store_true",
                        help="Copy the four already-frozen trees into the standard folder; no training or other model processing")
    args = parser.parse_args()
    if args.jobs == 0 or args.jobs < -1:
        parser.error("--jobs must be -1 or positive")
    if any((BASE / task).exists() for task in IDS):
        raise SystemExit("Final evaluation has started. The frozen configurations cannot be replaced.")
    if args.only_decision_trees:
        if args.replace:
            parser.error("--only-decision-trees updates existing tree paths; do not combine it with --replace")
        package_decision_trees()
        return
    paths = [FROZEN / f"{task}_manifest.json" for task in IDS]
    if any(p.exists() for p in paths) and not args.replace:
        raise SystemExit("Freeze exists. Inspect it, or explicitly use --replace before final evaluation.")
    versions, source_hashes, data_hash = software(), sources(), checksum(TRAIN)
    specs = configurations(args.jobs)
    raw = cp.load_training_frame(TRAIN)
    cframe = cp.prepare_training_frame(raw)
    rframe, _ = rp.prepare_training_frame(raw)
    if len(cframe) != 63329 or len(rframe) != 63125:
        raise RuntimeError("Development population changed; stop and review the protocol")
    frames = {"classification": (raw[cp.PREDICTOR_COLUMNS], cframe.IsCanceled.to_numpy()),
              "regression": (raw.loc[rframe.index, rp.PREDICTOR_COLUMNS], rframe.ADR.to_numpy())}
    for path in paths:
        if args.replace:
            path.unlink(missing_ok=True)  # Invalidate old success before any replacement work.
    freeze_id, cache, manifests = uuid4().hex, {}, {}
    for task in IDS:
        manifests[task] = dict(status="complete", frozen=True, freeze_id=freeze_id, task=task,
            timestamp=timestamp(), development_file=TRAIN.relative_to(ROOT).as_posix(), development_sha256=data_hash,
            eligible_records=len(frames[task][0]), folds=5, std_ddof=0,
            selection_metric="maximum mean CV F1" if task == "classification" else "minimum mean CV RMSE",
            source_sha256=source_hashes, software=versions, models=[], test_data_used=False,
            target="IsCanceled" if task == "classification" else "ADR",
            preparation="Existing classification schema/target validation; all development rows; predictor cleanup inside saved pipeline."
                if task == "classification" else "Existing regression preparation: positive booked nights; finite nonnegative ADR; target never imputed; predictor cleanup inside saved pipeline.")
    for spec in specs:
        task, key, pipeline = spec["task"], spec["id"], spec["pipeline"]
        X, y = frames[task]
        fingerprint = signature(pipeline)
        identity = joblib.hash((task, fingerprint, data_hash, source_hashes, versions))
        store = ROOT / "artifacts" / task / "frozen_supervised"
        local = store / f"{key}_{identity}.joblib"
        receipt_path = local.with_suffix(".json")
        provenance, action = "historical full-development experiment", "reused"
        path = cache.get((task, fingerprint))
        if path is not None:
            provenance = "identical complete pipeline configuration; shared verified artifact"
        else:
            try:
                path = historical_artifact(spec, data_hash)
            except (OSError, KeyError, ValueError):
                path = None
            if path is None and local.exists() and receipt_path.exists():
                receipt = read_json(receipt_path)
                if (receipt.get("identity") == identity and receipt.get("records") == len(X)
                        and receipt.get("full_development_fit") is True and receipt.get("sha256") == checksum(local)):
                    path, provenance = local, "previous verified full-development freeze receipt"
        if path is not None:
            try:
                fitted = joblib.load(path)
                check_pipeline(fitted, list(X.columns), fingerprint)
                if not np.isfinite(fitted.predict(X.iloc[:25])).all():
                    raise ValueError("Non-finite development predictions")
                del fitted
            except Exception as error:
                print(f"{task}/{key}: artifact cannot be verified ({error}); refitting fixed settings.", flush=True)
                path = None
        if path is None:
            print(f"{task}/{key}: fitting fixed configuration on {len(X):,} development rows", flush=True)
            fitted = clone(pipeline).fit(X, y)
            store.mkdir(parents=True, exist_ok=True)
            path = local if not local.exists() else store / f"{key}_{identity}_{freeze_id}.joblib"
            joblib.dump(fitted, path, compress=3)
            restored = joblib.load(path)
            check_pipeline(restored, list(X.columns), fingerprint)
            if not np.isfinite(restored.predict(X.iloc[:25])).all():
                raise RuntimeError(f"{task}/{key}: non-finite development predictions")
            np.testing.assert_allclose(fitted.predict(X.iloc[:25]), restored.predict(X.iloc[:25]), rtol=0, atol=1e-12)
            if task == "classification":
                np.testing.assert_allclose(fitted.predict_proba(X.iloc[:25]), restored.predict_proba(X.iloc[:25]), rtol=0, atol=1e-12)
            del fitted, restored
            write_json(path.with_suffix(".json"), dict(identity=identity, records=len(X), sha256=checksum(path),
                       development_sha256=data_hash, source_sha256=source_hashes, software=versions, full_development_fit=True))
            action, provenance = "refitted", "fixed configuration fitted on all eligible development rows in this freeze"
        # Reuse fitted bytes, but give every model ID the same folder/name/receipt format.
        if action == "reused":
            path = store_verified_copy(path, task, key, fingerprint, len(X), data_hash, source_hashes, versions)
        cache[(task, fingerprint)] = path
        model = joblib.load(path)
        check_pipeline(model, list(X.columns), fingerprint)
        if task == "classification" and list(model.classes_) != [0, 1]:
            raise RuntimeError("Classification artifact must expose classes [0, 1]")
        manifests[task]["models"].append(dict(id=key, name=spec["name"], family=type(model.named_steps["model"]).__name__,
            status="baseline" if key.endswith("baseline") else "tuned", representation=spec["representation"],
            hyperparameters=model.named_steps["model"].get_params(), preprocessing=str(model[:-1]),
            pipeline_signature=fingerprint, predictors=list(X.columns), seed=model.named_steps["model"].get_params().get("random_state"),
            validation=spec["cv"], artifact=path.relative_to(ROOT).as_posix(), sha256=checksum(path),
            provenance=provenance, action=action, development_records=len(X), fitted_verified=True, frozen=True,
            experiment=spec["experiment"], prediction_rule="estimator.predict()" if task == "classification" else "raw ADR prediction"))
        print(f"{task}/{key}: {action}; {path.relative_to(ROOT)}", flush=True)
        del model
    if sources() != source_hashes or checksum(TRAIN) != data_hash:
        raise RuntimeError("Source or development data changed during freezing")
    try:
        revision = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip()
        dirty = subprocess.check_output(["git", "status", "--porcelain", "--", "src", "requirements.txt"], cwd=ROOT, text=True).splitlines()
    except (OSError, subprocess.CalledProcessError):
        revision, dirty = None, ["Git information unavailable; source hashes are authoritative"]
    for task, manifest in manifests.items():
        if {m["id"] for m in manifest["models"]} != set(IDS[task]) or len(manifest["models"]) != len(IDS[task]):
            raise RuntimeError(f"Incomplete {task} freeze")
        metric = "f1" if task == "classification" else "rmse"
        selected = (max if task == "classification" else min)(manifest["models"], key=lambda m: m["validation"][metric])
        manifest.update(selected_model_id=selected["id"], git_revision=revision, uncommitted_source_changes=dirty)
        for model in manifest["models"]:
            model["selected_by_validation"] = model["id"] == selected["id"]
    # Both are written only after all 15 pipelines have passed verification.
    for task, manifest in manifests.items():
        write_json(FROZEN / f"{task}_manifest.json", manifest)
        print(f"{task}: selected by CV = {manifest['selected_model_id']}", flush=True)
    print(f"All 15 configurations frozen. Review {FROZEN} before final evaluation.")


def verify_freeze(check_objects=True, *, packaging_only=False):
    """Inference gate: verify BOTH complete freezes before any test-file access. No fit calls."""
    manifests = {}
    versions, current_sources = software(), sources()
    for task in IDS:
        manifest = read_json(FROZEN / f"{task}_manifest.json")
        records = manifest["models"]
        recorded_sources = dict(manifest.get("source_sha256", {}))
        if packaging_only:
            script = "src/evaluation/freeze_models.py"
            if recorded_sources.get(script) not in {PREVIOUS_FREEZE_SOURCE_SHA256, current_sources[script]}:
                raise RuntimeError("Unsupported freeze script revision; cannot perform packaging-only migration")
            recorded_sources[script] = current_sources[script]
        if (manifest.get("status") != "complete" or manifest.get("frozen") is not True or manifest.get("task") != task
                or manifest.get("target") != ("IsCanceled" if task == "classification" else "ADR")
                or manifest.get("eligible_records") != (63329 if task == "classification" else 63125)
                or manifest.get("folds") != 5 or manifest.get("test_data_used") is not False
                or manifest.get("software") != versions or recorded_sources != current_sources
                or manifest.get("development_sha256") != checksum(TRAIN)
                or len(records) != len(IDS[task]) or {m["id"] for m in records} != set(IDS[task])):
            raise RuntimeError(f"Invalid, incomplete or stale {task} freeze")
        metric = "f1" if task == "classification" else "rmse"
        selected = (max if task == "classification" else min)(records, key=lambda m: m["validation"][metric])["id"]
        if manifest.get("selected_model_id") != selected:
            raise RuntimeError("Frozen selection disagrees with the recorded CV rule")
        schema = cp.PREDICTOR_COLUMNS if task == "classification" else rp.PREDICTOR_COLUMNS
        for item in records:
            path = (ROOT / item["artifact"]).resolve()
            if (not path.is_relative_to((ROOT / "artifacts").resolve()) or not item.get("frozen")
                    or item.get("fitted_verified") is not True or item.get("development_records") != manifest["eligible_records"]
                    or item["predictors"] != schema or item["sha256"] != checksum(path)
                    or item["selected_by_validation"] != (item["id"] == selected)):
                raise RuntimeError(f"Invalid frozen artifact: {task}/{item['id']}")
            if check_objects:
                model = joblib.load(path)
                check_pipeline(model, schema, item["pipeline_signature"])
                if task == "classification" and (item["prediction_rule"] != "estimator.predict()" or list(model.classes_) != [0, 1]):
                    raise RuntimeError("Classification prediction convention changed")
                del model
        manifests[task] = manifest
    if manifests["classification"]["freeze_id"] != manifests["regression"]["freeze_id"]:
        raise RuntimeError("Manifests belong to different freezes")
    return manifests


def begin_evaluation(task, repeat):
    manifests = verify_freeze()  # Entire gate runs before test access.
    folder = BASE / task
    manifest_hashes = {t: checksum(FROZEN / f"{t}_manifest.json") for t in IDS}
    previous = read_json(folder / "evaluation_metadata.json") if folder.exists() and repeat else None
    if folder.exists() and not repeat:
        raise RuntimeError("Evaluation directory exists. --repeat permits inference with the SAME freeze and test file only.")
    if previous is not None and previous.get("manifest_sha256") != manifest_hashes:
        raise RuntimeError("Cannot repeat evaluation with a different freeze")
    folder.mkdir(parents=True, exist_ok=True)
    test_path = ROOT / "data/preprocessed/test.csv"
    test_hash = checksum(test_path)
    if previous is not None and previous.get("test_sha256") != test_hash:
        raise RuntimeError("Cannot repeat evaluation with changed test data")
    metadata = dict(status="started", task=task, timestamp=timestamp(), freeze_id=manifests[task]["freeze_id"],
        manifest_sha256=manifest_hashes, test_sha256=test_hash, software=software(),
        selected_model_id=manifests[task]["selected_model_id"],
        artifacts={f"{t}/{m['id']}": m["sha256"] for t in IDS for m in manifests[t]["models"]})
    write_json(folder / "evaluation_metadata.json", metadata)
    raw = pd.read_csv(test_path, dtype=str, keep_default_na=False)
    if len(raw) != 15833 or not raw.index.equals(pd.RangeIndex(15833)):
        raise RuntimeError("Unexpected shared test population or row order")
    metadata["shared_test_records"] = len(raw)
    return manifests[task], raw, folder, metadata


def finish_evaluation(task, metadata, records, convention):
    verify_freeze(check_objects=False)  # Recheck hashes and selection without reloading every model.
    if checksum(ROOT / "data/preprocessed/test.csv") != metadata["test_sha256"]:
        raise RuntimeError("Test data changed during inference")
    if any(checksum(FROZEN / f"{t}_manifest.json") != h for t, h in metadata["manifest_sha256"].items()):
        raise RuntimeError("Freeze manifests changed during evaluation")
    metadata.update(status="complete", evaluated_records=records, convention=convention, completed_at=timestamp())
    write_json(BASE / task / "evaluation_metadata.json", metadata)


def save_figure(fig, folder, filename):
    import matplotlib.pyplot as plt
    fig.text(.01, -.015, "Reserved test set. Highlighted model was selected by development CV, before test evaluation.", fontsize=9)
    fig.savefig(folder / filename, format="svg", bbox_inches="tight", facecolor="white")
    plt.close(fig)


def metric_bars(ax, table, metric, title):
    colors = ["#087e79" if "Forest" in name else "#b87532" if "Tree" in name else "#386cb0" for name in table.model_name]
    values = table[metric].to_numpy()
    padding = max(np.max(np.abs(values)), .01) * .02
    for i, value in enumerate(values):
        chosen = bool(table.iloc[i].selected_by_validation)
        ax.barh(i, value, color=colors[i], hatch="//" if table.iloc[i].status == "baseline" else "",
                edgecolor="#d39800" if chosen else "white", linewidth=2 if chosen else .5)
        ax.text(value + padding, i, f"{value:.4f}", va="center", fontsize=9)
    ax.set(yticks=np.arange(len(table)), yticklabels=table.model_name, title=title)
    ax.invert_yaxis()
    ax.set_xlim(min(0, values.min() - padding), values.max() + padding * 10)
    ax.grid(axis="x", alpha=.15)
    ax.set_axisbelow(True)


if __name__ == "__main__":
    main()
