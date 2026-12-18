# Freeze and final evaluation: commands

No scripts, tests, freezing or test evaluation were executed during implementation.

Run from **ML_Project**, with the Python environment containing the pinned `requirements.txt` packages.

## 1. Freeze first

```powershell
python -m src.evaluation.freeze_models --jobs 2
```

This fixes all **8 classification + 7 regression** configurations from existing experiment metadata and saved CV scores. It does not open `test.csv`, repeat CV, or run hyperparameter searches.

- Verified historical artifacts are reused when their parameters, complete pipeline, dataset identity, source provenance and checksums agree.
- The supplied previously verified regression-tree checksums are used with their historical metadata. Classification artifacts use their recorded refit/run manifests.
- Missing or unverifiable artifacts are fitted once on the entire applicable development population: 63,329 classification rows or 63,125 eligible regression rows. `--jobs` controls Random Forest fitting workers.
- Older Ridge/RF regression artifacts have no artifact-bound full-development receipt. Fixed configurations are refitted rather than assumed valid from fitted state alone. Existing files are preserved.
- All artifacts, including verified historical files, receive a model-specific file and JSON receipt under `artifacts/<task>/frozen_supervised/`. Reused models are copied without retraining.
- Selection is computed from recorded CV scores: highest classification F1, lowest regression RMSE. No result values or winner IDs are hard-coded.

Review:

```text
outputs/evaluation/supervised/frozen_models/
  classification_manifest.json
  regression_manifest.json
```

Both must say `status: complete` and have the same `freeze_id`. Check `selected_model_id`, each model's CV metrics, artifact path, `action` (reused/refitted) and provenance. Source fingerprints and uncommitted source status are recorded alongside the Git revision.

An existing freeze is not silently overwritten. If you intentionally need a replacement **before either final evaluation has started**:

```powershell
python -m src.evaluation.freeze_models --jobs 2 --replace
```

## 2. After reviewing the freezes, run final evaluation

If you already completed the original freeze and only need the four decision trees in the same folder/filename format, run this **before final evaluation**, instead of repeating the full freeze:

```powershell
python -m src.evaluation.freeze_models --only-decision-trees
```

This verifies the existing freeze, copies only the baseline/tuned classification and regression trees with matching JSON receipts, and updates their paths in both manifests. It never trains a model or opens the test set. Other model entries, model files, validation scores, selections and the freeze ID are preserved. Existing artifact checksums are checked without loading the other models. Changes to training/evaluation code, data or packages block this packaging-only update; the recorded original freeze-script revision alone is allowed to change. Do not add `--replace`.

```powershell
python -m src.evaluation.evaluate_all_classification
python -m src.evaluation.evaluate_all_regression
```

Both scripts first verify both manifests and all 15 artifacts. Missing/stale manifests, modified artifacts, changed sources or incompatible packages stop evaluation before test access. They never refit or tune anything and have no options for changing models, selection or thresholds.

Classification uses all 15,833 shared test records, class 1 as canceled, `estimator.predict()`, and the probability column identified from `classes_`. Regression reuses the existing positive-night eligibility and ADR target rules; it records excluded test rows. Residuals are actual ADR minus predicted ADR, with no prediction clipping.

## Outputs

```text
outputs/evaluation/supervised/
  frozen_models/                 # Two freeze manifests
  classification/
    test_results.csv             # All eight models: CV metrics and single-test metrics
    evaluation_metadata.json
    test_predictions/            # One small prediction CSV per model
    figures/                     # Six SVGs: F1, metrics, CV-vs-test, matrices, ROC, PR
  regression/
    test_results.csv             # All seven models: CV metrics and single-test metrics
    test_exclusions.csv
    evaluation_metadata.json
    test_predictions/            # Actual/predicted ADR, residual, stable test row number
    figures/                     # Five SVGs: RMSE, metrics, CV-vs-test, tuning, residuals
```

The highlighted/selected model always remains the model chosen by CV, even if another model scores better on the test set. No test-set standard deviations or CV-style error bars are invented. AP is Average Precision, not trapezoidal PR-AUC. SVGs should be opened and visually checked after your run.

Existing final outputs are not silently overwritten. For an intentional inference-only reproduction, with the exact same manifests, artifacts, source and test checksum:

```powershell
python -m src.evaluation.evaluate_all_classification --repeat
python -m src.evaluation.evaluate_all_regression --repeat
```

Evaluation metadata says `started` until all metrics, figures and post-evaluation checksum checks succeed, then `complete`. Do not treat a partial run as completed. A failed run with recorded freeze/test checksums can be repeated with `--repeat` using unchanged inputs. Once an evaluation directory exists, creating a new freeze is blocked.

The scripts do not alter historical experiments, comparison outputs, valid saved artifacts, Git branches or commits. Fitted joblib files remain local and must be excluded from the submitted ZIP under the existing project rules. JSON receipts/manifests are small metadata files, not fitted pipelines: keep them in Git and the ZIP. Each teammate must generate the corresponding fitted files locally; metadata alone cannot run inference. `.gitignore` does not filter a ZIP made manually; omit trained model/fitted pipeline files when preparing it. This file is usage documentation, not a results report.
