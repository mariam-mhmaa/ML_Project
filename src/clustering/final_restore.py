"""Regenerate ZIP-excluded artifacts and verify them against saved validation evidence."""

import joblib
import numpy as np
import pandas as pd
from sklearn.decomposition import PCA
from sklearn.pipeline import Pipeline
from threadpoolctl import threadpool_limits

from src.clustering.final_evaluation import FREEZE, read_json, verify_freeze
from src.clustering.final_study import ARTIFACTS, OUTPUT, THREADS, Development, fit_model, write_json
from src.preprocessing.clustering.population import ROOT, fingerprint


REBUILT = ARTIFACTS / "reproduced"
ATTESTATION = REBUILT / "reconstruction.json"


def load_verified_reproduction(original):
    evidence = read_json(ATTESTATION)
    if evidence["original_freeze_sha256"] != fingerprint(FREEZE):
        raise ValueError("Reproduced artifacts belong to a different clustering freeze")
    entry = evidence["artifacts"][original]
    path = REBUILT / (ROOT / original).name
    if path.relative_to(ROOT).as_posix() != entry["path"] or fingerprint(path) != entry["sha256"]:
        raise ValueError(f"Reproduced artifact failed the integrity check: {original}")
    return joblib.load(path)


def restore():
    study = Development()
    frozen = verify_freeze(study.population, allow_missing_artifacts=True)
    if study.key != frozen["study_key"]:
        raise ValueError("Reproduction requires the frozen development implementation and software versions")
    runs = {row["id"]: row for row in study.records()}
    pca = PCA(n_components=2, svd_solver="full").fit(study.references["primary"].transform(study.fit))
    expected_variance = frozen["evaluation"]["pca_explained_variance"]
    np.testing.assert_allclose(pca.explained_variance_ratio_, expected_variance, atol=1e-10)
    projected = pca.transform(study.comparison.matrices["primary"].loc[study.comparison.panel].to_numpy())
    source = OUTPUT / "validation"
    models = {}
    for name, meta in frozen["models"].items():
        prep, X, Y, _ = study.prepared(meta["representation"])
        if prep.manifest() != read_json(OUTPUT / "features" / f"{name}.json"):
            raise ValueError(f"Fitted feature manifest changed: {name}")
        model, _, _ = fit_model(runs[meta["id"]], X)
        saved = pd.read_csv(source / name / "assignments.csv", index_col="booking_id")
        if not saved.index.equals(study.validation.index):
            raise ValueError(f"Validation booking order changed: {name}")
        np.testing.assert_array_equal(model.predict(Y), saved.cluster)
        if meta["algorithm"] == "gmm":
            np.testing.assert_allclose(model.predict_proba(Y), saved.filter(like="responsibility_").to_numpy(), atol=1e-10)
        common = study.comparison.evaluate(saved.cluster)
        historical = read_json(source / name / "metrics.json")["metrics"]
        for geometry, values in common.items():
            for metric, value in values.items():
                np.testing.assert_allclose(value, historical[geometry][metric], rtol=1e-8, atol=1e-10)
        panel = pd.read_csv(source / name / "panel_projection.csv", index_col="booking_id")
        if panel.index.tolist() != study.comparison.panel:
            raise ValueError(f"Validation panel changed: {name}")
        np.testing.assert_allclose(projected, panel[["pc1", "pc2"]], atol=1e-10)
        models[meta["artifact"]] = Pipeline([("preprocess", prep), ("model", model)])

    rebuilt = {**models, **{frozen["references"][name]: prep for name, prep in study.references.items()},
               frozen["projection"]: pca}
    REBUILT.mkdir(parents=True, exist_ok=True)
    evidence = {"original_freeze_sha256": fingerprint(FREEZE), "validation_rows": len(study.validation), "artifacts": {}}
    for original, value in rebuilt.items():
        path = REBUILT / (ROOT / original).name
        temporary = path.with_suffix(".joblib.tmp")
        joblib.dump(value, temporary, compress=3)
        loaded = joblib.load(temporary)
        if original in models:
            np.testing.assert_array_equal(loaded.predict(study.validation), value.predict(study.validation))
        temporary.replace(path)
        evidence["artifacts"][original] = {"path": path.relative_to(ROOT).as_posix(), "sha256": fingerprint(path)}
    write_json(ATTESTATION, evidence)
    return evidence


if __name__ == "__main__":
    with threadpool_limits(limits=THREADS):
        result = restore()
    print(f"Reproduced {len(result['artifacts'])} artifacts against {result['validation_rows']:,} validation bookings.")
