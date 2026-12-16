# Workflow decisions and remaining migrations

This file separates implemented changes from remaining protocol migrations.
Supervised model results are retained; clustering was rerun after its guest-total fix.

## Implemented in this revision

- Classification experiments build their current task view directly from the
  shared train.csv. The prepared classification CSV is an optional inspection
  output, not a training prerequisite.
- The saved classification modeling pipeline includes predictor-only cleaning.
  It accepts raw-format predictors without IsCanceled and preserves missing
  Children until a training-median imputer is fitted. Actual missing values and
  text markers follow the same rule.
- Regression, classification, and clustering use TrainingMedianImputer from
  src/preprocessing/shared.py. Regression retains its existing indicator and
  feature order; no new predictive feature was introduced in any task.
- Clustering estimates Children before TotalGuests; known Adults/Babies are
  preserved. All clustering outputs were regenerated, previous outputs archived,
  and a complete ordinary-input K-Means pipeline saved and reload-checked locally.
- Classification inspection data and audit tables were regenerated with missing
  Children left unknown. Dataset preparation learns no median.
- outputs/preprocessing/child_imputation_impact.json verifies exactly identical
  supervised training/validation representations in all five folds and on the
  full training data. Classification fold assignments match the saved run.
  Consequently this change requires no supervised model/search reruns.
- The classification missing-marker audit preserves the legitimate country NA.
- Importing Ridge/Random Forest experiments, the split script, or EDA plotting
  no longer starts their data processing, training, or output writes.
- The raw data and shared split remain unchanged. Old supervised artifacts must
  still be regenerated or explicitly wrapped and verified before relying on the
  current predictor-only interface.

## Working protocol and remaining migrations

- Share fixed source-field normalization and validation code, and reuse it for
  dataset preparation and inference. Keep targets separate from predictor
  cleaning. Reuse approved CN/CHN and TMP/TLS country aliases during prediction.
- Use one shared child-count imputation policy: a median fitted on the applicable
  training portion. Supervised CV fits it within each training fold. Final
  supervised pipelines fit it on development training rows, never test rows.
  Clustering fits its own instance on the declared clustering population.
- Impute Children before computing TotalGuests. Preserve known Adults/Babies.
  Do not fit one global median before train/test splitting.
- Preserve/report missingness. Any decision to add a predictive missingness flag
  changes the feature representation and must be recorded with affected reruns.
- Preserve the existing outer split while explicitly documenting selected-input
  overlap; grouped CV still keeps matching selected inputs together. Adopting a
  stricter outer split is a separate protocol revision requiring dependent reruns.
- Regression selects by lowest mean five-fold RMSE; also report MAE, MSE, R2.
- Classification selects by highest mean cancellation-class F1; also report
  accuracy, precision, recall, ROC-AUC, average precision, and confusion matrices.
  Use probability scores for ROC-AUC/AP. Keep the current class decision rule
  unless threshold tuning is separately validated on training data.
- Use fold means with population standard deviation (ddof=0) in common CV
  comparison tables. Label pooled out-of-fold summaries separately. Do not
  describe fold standard deviation as a confidence interval.
- Clustering compares silhouette (higher), Davies-Bouldin (lower), cluster sizes,
  interpretability, and runtime on a declared common evaluation representation
  and sample. Do not choose parameters using ADR or cancellation outcomes.
- Continue grouped CV for tuning; nested CV is not required for the chosen
  train/test-plus-CV design. Freeze workflows and deployment choices before final
  test evaluation. Never tune in response to final test scores.

## Required follow-up before final report/application

- [x] Migrate the agreed common imputation policy; fix and rerun clustering.
- [ ] Verify approved country normalization gives identical values for current
      regression training rows; update/regenerate inference artifacts as needed.
- [ ] Complete shared numeric, real-date, and predictor-schema validation.
- [ ] Make evaluation summaries consistent, reusing saved fold scores where possible.
- [ ] Reconcile preliminary EDA recommendations with actual final modeling rules.
      In particular: BookingChanges, DaysInWaitingList, ADR capping, Children.
      Reminder: do this before assembling the final report and GUI analysis views.
- [ ] Document the outer split overlap and prediction-time snapshot limitations.
- [ ] Complete model experiments, selected artifacts, and GUI integration.

If data, folds, imputed values, or predictive features change, rerun dependent
experiments and record a new result version. Documentation, import-only
refactoring, and equivalent input packaging do not by themselves require
repeating every hyperparameter search.
