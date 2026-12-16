# Member 2 — Milestone 2 classification experiments

## Scope and experimental contract

Extend the original Milestone 1 classification work using the shared preprocessing revision integrated from original main (9176e57). Historical Milestone 2 search, fold, OOF and per-run summary files remain unchanged. The target is IsCanceled (1 = canceled). Retain the 23 booking-creation-oriented predictors and documented snapshot limitation. The final test set is not opened during model development. The outer split groups complete source rows, not selected inputs; the final audit reports selected-input overlap without silently changing the shared holdout.

The loader now reads the shared `data/preprocessed/train.csv`, checks its normalized SHA-256, and reconstructs the prior prepared classification CSV (only for compatibility checking) with exactly the recorded historical hash. It checks the unchanged historical fold file, row order, labels and group IDs; new missing-child groups must also stay within one fold. The shared predictor-only cleaner preserves unknown Children until a training-fitted median imputer. Country aliases TMP/TLS and CN/CHN are normalized, including at inference. The RF pipeline uses unscaled imputed numerics; LR, PCA and LDA use imputation before scaling. All learned steps remain fold-local. No target is needed at inference. See [integration evidence](classification_preprocessing_integration.md).


## Running in VS Code

From the repository root, use the pinned environment (see root README). No new search is required for this preprocessing change. Replay the already selected candidates, confirm their historical predictions, and refit their new artifacts:

```powershell
$py = '.\.venv\Scripts\python.exe'
& $py -m pip check
& $py -m unittest discover -s tests -p test_classification_milestone2.py -v
& $py -m src.classification.refit_frozen --jobs 4
```

The refit command verifies exact feature matrices first, performs only the 30 fixed-configuration CV fits (no search), then fits each of six candidates on all development data and checks serialized predictions. It requires the same pinned package versions, writes a manifest only on full success, and does not open the final test split. An equivalence-only run is available via `python -m src.classification.verify_shared_preprocessing`.

On macOS/Linux use .venv/bin/python. The LogisticRegression l1_ratio API requires scikit-learn >=1.8 (the repository pins 1.9.1). l1_ratio=0 means L2, 1 means L1. Do not silently change dependencies.

If a genuinely new experiment is required, the original search commands remain available (tune_random_forest, train_logistic_regression, compare_pca_lda). Each training command accepts --quick for a small candidate set on the same five full-data folds. Quick outputs and artifacts have separate milestone2_shared_quick folders; do not report quick runs as full optimization. RF --jobs 4 limits estimator workers; search is serial to avoid nested parallelism. PCA/LDA use dense features and temporary fold-local disk caching. Run individually with sufficient RAM and several GB free disk. Optional --cache-dir points to an existing folder. Caches are removed after search.

## Experiment settings and reasoning

- RF baseline: original Milestone 1 encoder, default 100 trees, seed 42. The deterministic cleanup wrapper must preserve prepared features. Historical validation F1 = 0.8047604074.
- RF tuned: 40 random candidate configurations by default; all nine learning parameters are listed in RF_SPACE in model_pipelines.py (tree count, depth, split size, leaf size, feature subset, criterion, bootstrap sample fraction, class weighting, pruning). Keep bootstrap enabled; seed and worker count are execution controls. Select highest mean validation F1, not merely smallest train-validation gap.
- Logistic baseline: liblinear, C=1, L2, unweighted, 2000 iteration cap. Numeric features standardized; one-hot indicators remain binary.
- Logistic tuned: grid search of six C values, L1/L2 and class weights (24 configurations).
- Logistic + PCA: same grid plus 10, 25, 50, 100, 200 components (120 configurations). Randomized SVD with seed 42. Select component count and regularization jointly on development CV, record cumulative explained variance.
- Logistic + LDA: same LR grid; SVD-based supervised transformation fitted within training folds, one component for two classes.

Default prediction threshold 0.5; no threshold optimization. Primary metric: cancellation-class F1. Tuned CV scores use the same folds that selected hyperparameters and may be optimistic. They are not independent final test scores. Tuning does not guarantee a smaller gap or better performance.

## Results and artifacts

Each experiment writes fold_metrics.csv, oof_predictions.csv, summary.csv, metadata.json, confusion matrix, ROC and PR plots. Tuned experiments also write search_results.csv and search_summary.json. PCA additionally writes pca_explained_variance.csv and its plot. Historical summary contains fold mean/sample std; shared comparison tables recompute population std from the existing fold scores. Summary also contains pooled OOF metrics, fit time, search time, and train-validation F1 gap. Average precision summarizes the PR curve. Complete pipelines are fitted on all development data, saved in artifacts/classification/milestone2_shared/ after the verified refit; new artifacts are checked after reload. Earlier artifacts remain in artifacts/classification/milestone2/. Do not commit fitted models; the existing .gitignore excludes them.

Output root: outputs/classification/milestone2/. Subdirectories: random_forest/baseline, random_forest/tuned, logistic_regression/baseline, logistic_regression/tuned, dimensionality_reduction/pca, dimensionality_reduction/lda, comparison. The comparison command defaults to the six historical runs and recomputes population SD; use --shared-runs only for newly repeated searches. New runs write outputs/classification/milestone2_shared/ so historical evidence is not overwritten. Share comparison CSVs, best settings and PCA variance with Member 3. These are only Member 2's experiments; Decision Tree and Ridge PCA are teammates' tasks.

## Final holdout — coordinate with Member 3

After freezing candidates, selection criterion, preprocessing, settings and threshold, coordinate team-wide selection and final evaluation. The explicit command evaluates all six frozen pipelines without tuning (example uses the Member 2 proposed RF; confirm the candidate with the team):

```powershell
& $py -m src.classification.evaluate_frozen --confirm-final-test --selected rf_tuned
```

Do not run this command during development. It writes freeze_manifest.json, test_metrics.csv, predictions, plots and the selected-predictor overlap audit. It requires the successful pinned-environment refit manifest and verified artifact hashes, and refuses an existing final_test directory. Output is under milestone2_shared/final_test; do not run if the team already evaluated the holdout elsewhere. If interrupted, preserve partial evidence and coordinate recovery; never use test scores to change settings. Member 3 may instead use a shared evaluation backend.

## Verification status

The user successfully ran all three synthetic tests and all six full development experiments on Python 3.14.4 with the pinned dependencies. All six recorded data/fold hashes match. See the [complete findings and diagrams](classification_milestone2_results.md) for the measured results and limitations. The exact integration equivalence audit has been added; the updated frozen refit must still be executed in the pinned environment before test evaluation. The reserved test remains untouched; Member 3 coordinates the final evaluation. The report generator reads recorded development outputs only.
