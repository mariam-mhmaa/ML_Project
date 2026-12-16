# Cancellation Decision Tree: Member 3

This is your **classification** tree. The earlier regression tree predicts ADR; this tree predicts `IsCanceled`: **0 = not canceled, 1 = canceled**. It asks a series of questions about booking fields. At a final branch (a leaf), training examples determine the predicted class and the cancellation probability score.

## Commands

Run from the terminal inside **ML_Project**, using the Python environment with `requirements.txt` installed:

```powershell
python -m src.classification.train_decision_tree --help
python -m src.classification.train_decision_tree --jobs 2
python -m unittest discover -s tests -v
```

The first command explains options without training. The second runs the complete baseline, search and selected-model evaluation, creates charts and saves both fitted pipelines. Two workers are used for the search; use `--jobs 1` for lower memory usage. Progress lines show completed search fits. The last command runs the project's automated checks; its tree checks use small synthetic bookings.

Optional smoke test:

```powershell
python -m src.classification.train_decision_tree --quick --jobs 2
```

This tests only two settings on the same five folds. It writes to separate `milestone2_shared_quick` directories. It is not a substitute for the full search.

## Decisions preserved

- **Source:** shared `data/preprocessed/train.csv`, not an optional prepared classification CSV. The existing `load_development()` checks the historical input and fold hashes before training. Its legacy zero-filled copy is used only to check historical compatibility, not as model training data. No split regeneration is needed.
- **Population:** all 63,329 classification training rows. Zero-night bookings remain eligible for cancellation prediction; the ADR regression population rule does not apply here.
- **Features:** the existing 23 predictors. The assumed prediction point is booking creation; because published snapshots are not verified creation-time records, this remains a documented proxy assumption. `IsCanceled` is the answer, never an input. Excluded predictors are `ReservationStatus`, `ReservationStatusDate`, `AssignedRoomType`, `BookingChanges`, `DaysInWaitingList`, `DepositType`, and `ADR`, following the agreed timing/leakage decisions.
- **Cleaning inside the saved pipeline:** reuse `BookingCleanup`, which strips spaces, preserves missing Children, maps missing Country to Unknown, maps Agent/Company NULL to NotApplicable, and applies approved country aliases `CN -> CHN`, `TMP -> TLS`. Country `NA` remains a legitimate code.
- **Learned preprocessing:** the shared numeric training-median imputer and categorical one-hot encoder are fitted separately in each training fold. Children are not filled globally or silently assumed zero. No new missingness flag or feature is added.
- **Representation:** same preprocessing as the Random Forest classifier. Trees do not need scaling; one-hot categorical indicators and numerical features enter the tree without PCA/LDA. “Original” means no dimensionality reduction, not unprocessed strings. The project's assigned PCA/LDA comparisons remain with Logistic Regression and Ridge.
- **Validation:** reuse the five historical stratified grouped classification folds. Stratification approximately preserves class proportions; grouping keeps matching selected inputs together. The loader verifies both historical and current groups. This script also verifies fold membership, matching-input separation and the presence of both classes in each fold.
- **Decision rule:** use the classifier's own `predict()`, without threshold tuning. With equal binary probabilities, its default selects class 0; do not replace it with a manual `probability >= 0.5` rule.
- **Selection:** highest mean validation F1 for canceled bookings (class 1). Report fold means and population standard deviations (`ddof=0`). Keep pooled out-of-fold diagnostics separately labeled.
- **Reserved test:** never opened here. The shared outer split remains unchanged; selected-input overlap across that outer split is a known reporting issue, not something this new script silently fixes.

## Baseline and tuning

Baseline: `DecisionTreeClassifier(random_state=42)` with other defaults, including Gini impurity, unrestricted depth, one booking per leaf, and no class weighting. It may memorize training bookings.

Full tuning uses GridSearchCV with **24 configurations**, each tested on all five folds (120 search fits):

| Setting | Values | Why test it? |
| --- | --- | --- |
| `max_depth` | 5, 10, 20, None | Limits the number of successive questions; shallower trees can memorize less. |
| `min_samples_leaf` | 1, 5, 20 | Requires more bookings to support each final prediction. |
| `class_weight` | None, balanced | Tests whether emphasizing the less frequent class improves cancellation F1. Balanced weights are calculated from each training fold only. |

`min_samples_split` stays at its default 2; leaf-size constraints already restrict splitting. The default configuration is included in the grid. Criterion and decision threshold are fixed. The selected settings are then replayed on the same folds and refitted on all development training rows. No test scores influence these choices.

## Reading the metrics

| Metric | Simple meaning |
| --- | --- |
| Accuracy | Fraction of all bookings classified correctly. |
| Precision | Of bookings predicted canceled, how many actually canceled? |
| Recall | Of bookings that actually canceled, how many did we catch? |
| F1 | Combines precision and recall; our main selection score. |
| ROC-AUC | How well cancellation scores rank canceled bookings above non-canceled bookings across possible cutoffs. |
| Average precision | Summarizes precision/recall using probability scores; not the same calculation as trapezoidal PR-AUC. |

Higher is better for these metrics. ROC-AUC and average precision use probability scores, not only predicted 0/1 labels. Confusion matrices have **actual labels in rows, predicted labels in columns**. Training-versus-validation F1 gaps help identify memorization.

An out-of-fold (OOF) prediction is made when that booking is held out from that fold's fitting. Tuning and OOF replay share the same five folds; tuned OOF scores are selection diagnostics, not an independent final performance estimate. Fold standard deviation describes variation; it is not a confidence interval.

## Files

New source: `src/classification/train_decision_tree.py`. New tests: `tests/test_decision_tree_classification.py`. Existing teammates' source is reused without edits.

```text
outputs/classification/milestone2_shared/decision_tree/
  results.csv                    # Baseline/tuned mean fold scores and population SD
  best_parameters.json           # Selected settings, full parameters and fitted sizes
  fold_assignments.csv           # Training row number, predictor group, historical fold
  run_manifest.json              # Successful run must say status: complete
  inference_checks.json          # Raw/clean parity, missing/unseen values and artifact hashes
  baseline_vs_tuned.png           # Training/validation F1 comparison
  tree_first_levels.png          # Tuned tree's first levels
  baseline/ and tuned/
    fold_metrics.csv             # Training/validation scores, confusion counts and fit times
    summary.csv                  # Fold means/SD and separately prefixed oof_ scores
    oof_predictions.csv          # Class predictions and cancellation scores
    confusion_matrix.csv
    confusion_matrix.png
    roc_curve.png
    precision_recall_curve.png
    metadata.json
  tuned/
    search_results.csv           # Every evaluated candidate
    search_summary.json          # Grid, F1 selection rule, best settings and elapsed time
artifacts/classification/milestone2_shared/
  dt_baseline.joblib
  dt_tuned.joblib
```

The manifest records data/fold/code hashes, packages, exclusions, seed, candidate count and inference verification. Each model's metadata records parameters, timing and versions. A rerun replaces only this tree's own outputs/artifacts; while it is running, its manifest says `running`, not `complete`.

The root manifest hashes raw file bytes. The reused per-model metadata uses normalized text hashes for historical data/fold compatibility, so those checksum formats can differ with line endings.

The tree picture's numeric thresholds use original units. Categorical thresholds refer to 0/1 encoded indicators. If balanced class weighting is selected, displayed class values reflect those weights. The image shows only the first levels, not the entire tree.

Saved joblib files already contain cleanup, imputation, encoding and the classifier. They require the corresponding repository Python classes and dependencies; inference does not train anything. Use the full-search files for later integration, not the quick artifacts. Artifacts remain local and excluded from Git and the submitted ZIP under the existing rules.

## Load without training

From the repository root, with `booking` as a one-row DataFrame containing the 23 predictor fields (no IsCanceled or ADR needed):

```python
import joblib

pipeline = joblib.load("artifacts/classification/milestone2_shared/dt_tuned.joblib")
prediction = int(pipeline.predict(booking)[0])
positive_column = list(pipeline.classes_).index(1)
cancellation_score = pipeline.predict_proba(booking)[0, positive_column]
```

## Requirement coverage and later team integration

This implementation supplies the third classification family with baseline/tuned CV results, all required classification metrics, confusion matrices, ROC/PR charts, tuning evidence, training times, reproducible commands and complete inference artifacts. The original course specification is `../CSE382_Project_Description_Milestones.pdf` relative to the repository root (classification: sections 8, 11, 12; saved inference: sections 5 and 13).

The following are still **team-level final steps**, not automatically completed by training this tree: consolidate comparisons across all model families; freeze the deployed workflows; run final supervised test evaluation once decisions are fixed; integrate the selected artifacts with the application; include final results and the complete leakage audit in the report/README. Member 2's comparison/evaluation scripts currently enumerate their own models, so they do not automatically include this new tree. Their code and their recorded results are unchanged.

## Verified full run

The complete 24-configuration search and both model evaluations finished successfully. All 63,329 row-to-fold assignments exactly match the historical classification folds. These are **mean validation-fold scores**, not final test results:

| Metric | Baseline | Tuned |
| --- | ---: | ---: |
| Accuracy | 0.8090 | 0.8247 |
| Precision for canceled bookings | 0.7763 | 0.7743 |
| Recall for canceled bookings | 0.7627 | 0.8193 |
| F1 for canceled bookings | 0.7694 | 0.7961 |
| F1 fold standard deviation | 0.0056 | 0.0036 |
| ROC-AUC | 0.8066 | 0.9049 |
| Average precision | 0.6971 | 0.8725 |

Selected settings: **`max_depth=10`, `min_samples_leaf=1`, `class_weight="balanced"`**. Other settings remain at their seeded defaults. Tuning catches more actual cancellations while precision is nearly unchanged, slightly lower. It wins by our fixed F1 selection rule; it is not automatically the team's best classifier.

The baseline training F1 was 0.9907 versus validation F1 0.7694 (gap 0.2213). The tuned training F1 was 0.8302 versus validation F1 0.7961 (gap 0.0341). The full-training tree shrank from depth 51 / 7,427 leaves to depth 10 / 378 leaves. This is much less memorization and better validation F1.

All **34 project tests passed**. Both saved pipelines passed fresh-process prediction checks with raw booking fields, missing Children, country aliases and unseen categories. Source, shared-training, historical-fold and artifact hashes were verified. The reserved test file was not opened. The full run took about **12 minutes** here with two search workers; times vary by machine. The reports and models already exist, so training only needs rerunning when you want to regenerate them.
