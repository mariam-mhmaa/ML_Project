# Member 2 — Milestone 2 classification methodology

## 1. Objective and data

Predict booking cancellation (`IsCanceled=1`) using 23 booking-creation-oriented predictors. The shared development dataset has 63,329 bookings and 26,462 positive labels. A fixed outer test set of 15,833 bookings is reserved for the coordinated final evaluation. See [results and findings](classification_milestone2_results.md) for the full evaluation.

- Five-fold stratified grouped cross-validation: identical selected predictor vectors stay in one fold; stratification aims to preserve cancellation proportions.
- The seven outcome-related or timing-sensitive columns are excluded: ReservationStatus, ReservationStatusDate, AssignedRoomType, BookingChanges, DaysInWaitingList, DepositType and ADR.
- The source is `data/preprocessed/train.csv`. The model loader validates the source/fold hashes, row order, labels and grouping.
- All learned transformations are fitted within the training portion of each fold; the validation rows are transformed without refitting.
- After choosing settings by mean cancellation-class F1, the six selected models are evaluated on the same folds, then fitted on the full development set.

## 2. Final preprocessing pipelines

| Step | Random Forest | Logistic Regression | LR + PCA/LDA |
|---|---|---|---|
| Predictor cleanup | Shared cleaner, approved country aliases | Same | Same |
| Missing numeric values | Training median | Training median | Training median |
| Categorical values | One-hot encoding | One-hot encoding | One-hot encoding |
| Numerical scaling | None | StandardScaler | StandardScaler |
| Representation | Sparse encoded | Sparse encoded | Dense encoded, then PCA/LDA |

One-hot encoding converts nine categorical attributes into 591 binary indicators on the full-development fit. Alongside 14 numeric predictors this yields 605 dimensions. Fold-specific category counts differ, so individual folds have 568–574 dimensions. Categorical indicators stay binary. Missing Children values receive the training-only median (zero on this dataset); unknown categories at inference are handled by the encoder. LDA is supervised and uses only training-fold labels.

## 3. Experiments and selection

- **Random Forest baseline:** 100 trees, default tree depth and regularization, seed 42.
- **Random Forest tuned:** 40 configurations via RandomizedSearchCV; best F1 uses 300 trees, depth 32, minimum split 5, minimum leaf 2, max features 0.1, Gini, balanced class weights and 0.85 bootstrap sampling.
- **Logistic Regression baseline:** liblinear, C=1, L2, no class weighting, maximum 2,000 iterations.
- **Logistic Regression tuned:** GridSearchCV of six C values, L1/L2 and class weights (24 configurations); best is C=0.1, L2, balanced.
- **LR + PCA:** same LR settings grid plus 10, 25, 50, 100 or 200 components (120 configurations); best is 200 components, C=0.1, L2, balanced.
- **LR + LDA:** one discriminant component for the binary target; same LR grid (24 configurations); best is C=0.001, L1, balanced.

All use the default decision threshold of 0.5, without threshold tuning. Main selection metric is positive-class F1; also report accuracy, precision, recall, ROC-AUC, average precision, train-validation gap and pooled out-of-fold confusion matrices. Mean and population SD use the five validation folds. Search and selected-configuration evaluation share those folds, so the reported metrics are not independent final test scores.

## 4. Results and reproducibility

All six selected configurations have successfully passed the five-fold replay and full-development refit in the pinned Python 3.14.4 / scikit-learn 1.9.1 environment. All 26 repository tests passed. The best Member 2 configuration is tuned Random Forest (mean CV F1 = 0.818559).

- [Full results and diagrams](classification_milestone2_results.md)
- [Verified fold scores and timing](../outputs/classification/milestone2/comparison/verified_refit_metrics.csv)
- [Combined comparison data](../outputs/classification/milestone2/comparison/report_metrics.csv)
- [Refit manifest and provenance](../outputs/classification/milestone2_shared/integration/refit_manifest.json)
- [Technical audit](classification_preprocessing_integration.md)

Original search and evaluation results remain under `outputs/classification/milestone2/` for traceability. The verified six-model refit manifest is under `outputs/classification/milestone2_shared/integration/`. Fitted pipelines are stored locally under `artifacts/classification/milestone2_shared/`; they are intentionally excluded from Git.

### Reproduce the selected configurations (Windows PowerShell)

Use the pinned requirements and run from the repository root. If the verified artifacts already exist, no additional training is required.

```powershell
$py = '.\.venv\Scripts\python.exe'
& $py -m pip check
& $py -m unittest discover -s tests -v
& $py -m src.classification.refit_frozen --jobs 4
```

This command performs the compatibility checks, 30 selected-configuration validation fits and six full-development fits. It verifies reloaded predictions and writes a successful manifest only when every configuration passes; no final test data is opened. Use `.venv/bin/python` on macOS/Linux.

For reproducibility of the search procedure, the training commands are `src.classification.tune_random_forest`, `src.classification.train_logistic_regression` and `src.classification.compare_pca_lda` (run as Python modules). Each has a reduced `--quick` smoke-test mode; it is not a full search. New experiments write to separate shared-preprocessing output directories without replacing the recorded evidence. Regenerate the final comparison SVGs and CSVs with `node tools/build_classification_figures.mjs` (Node.js 18+).

## 5. Reserved test — coordinate with Member 3

The six Member 2 settings are fixed; team-wide selection, including Decision Tree, is still pending. When the team approves the freeze and evaluation protocol, use the shared evaluation backend or:

```powershell
& $py -m src.classification.evaluate_frozen --confirm-final-test --selected rf_tuned
```

Do not run during development or use test scores to tune models. The evaluator requires a successful refit manifest and matching local artifact hashes, and refuses an existing final-test output directory. The outer split groups complete source rows, not selected inputs; the final evaluation reports selected-predictor overlap without silently changing the shared holdout. The booking-time snapshot assumption remains unverified.
