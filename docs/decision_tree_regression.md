# Decision Tree regression: Member 3

This experiment predicts **ADR**, the average daily rate of a hotel booking. It is the regression tree only; the cancellation classification tree is a separate task.

A tree repeatedly asks questions about booking features, such as the room type or stay length. Each answer sends the booking down a branch. At the final branch (a leaf), the prediction is the average ADR of the training bookings that reached it. A very deep tree can memorize training bookings, so we compare a default tree with trees whose size is controlled.

## Run from the ML_Project folder

```powershell
python src/regression/train_decision_tree.py --help
python src/regression/train_decision_tree.py
python -m unittest discover -s tests -v
```

- `--help` describes the command without loading data or training.
- The second command runs both baseline and tuning, writes reports and pictures, and saves two fitted pipelines. It uses one worker by default. Optional `--jobs 2` runs search fits on two workers, using more memory.
- The last command runs the project's automated checks, including a small synthetic-data test of this experiment. It does not rerun the full real-data training.

If dependencies are missing, use `python -m pip install -r requirements.txt` with the same Python environment. Existing shared `data/preprocessed/train.csv` must already be present. No dataset preparation or splitting command is needed again.

## What training does

1. Reads the existing **shared training split only**. It does not open the reserved test split or change any dataset.
2. Reuses `src/preprocessing/regression/preprocessing.py`: the same 23 predictors, eligibility rules and preprocessing as the other regression models. Positive-night bookings with ADR zero are retained; zero-night rows are excluded and listed. Outcome fields such as `IsCanceled` and `ReservationStatus` are excluded.
3. Makes the same five grouped validation folds as the existing regressors. Identical cleaned predictor combinations stay together, even when ADR differs. A fold is one turn in which part of the training data acts as validation and the rest trains the pipeline.
4. Fits missing-value estimates, category encoding and scaling using each fold's training portion only. The tree reuses the existing scaler for consistency; trees do not require scaling. “Original features” means the existing encoded/scaled features without PCA.
5. Evaluates the **baseline**: `DecisionTreeRegressor(random_state=42)` with other defaults.
6. Tunes **24 combinations**, each evaluated on all five folds:

   | Setting | Values | Meaning |
   | --- | --- | --- |
   | `max_depth` | 5, 10, 20, None | Maximum number of levels of questions; None allows unrestricted depth. |
   | `min_samples_leaf` | 1, 5, 20 | Minimum training bookings that can remain in a final leaf. |
   | `min_samples_split` | 2, 10 | Minimum training bookings a node needs before it can split. |

7. Selects the settings with the **lowest mean validation RMSE**. RMSE measures prediction error in ADR units and penalizes large errors. MAE is average absolute error, MSE is average squared error, and R² compares predictions with a constant mean prediction (1 is perfect; it can be negative).
8. Saves training and validation scores to show possible memorization. Main comparisons use the mean of the five validation scores, with population standard deviation (`ddof=0`) showing how much scores vary between folds.
9. Refits both configurations on all eligible **training** rows and saves their complete pipelines. Reloads each saved file and verifies matching predictions from predictor fields alone, including rows with missing Children/Country where present.

The additional out-of-fold predictions come from a model that did not fit that booking's fold. The tuned settings were selected using these same folds, so these are **selection diagnostics**, not an independent final performance estimate. The test set remains for the team's frozen final choices. This script does not select the winning regression model across teammates.

## Files and results

Implementation: `src/regression/train_decision_tree.py`. Checks: `tests/test_decision_tree_regression.py`. This guide: `docs/decision_tree_regression.md`. Existing teammates' source files are reused without edits.

```text
outputs/regression/decision_tree/
  results.csv                    # Baseline/tuned fold means and standard deviations
  cv_fold_metrics.csv            # Training and validation scores for each fold
  baseline_tuning_results.csv    # Default configuration's validation results
  tuned_tuning_results.csv       # All 24 candidates, including rejected ones
  best_parameters.json           # Selected settings and fitted tree sizes
  fold_assignments.csv           # Source training row, group and validation fold
  preparation_exclusions.csv     # Zero-night training rows excluded from regression
  validation_predictions.csv     # Actual/predicted ADR and errors, one row per model/booking
  oof_diagnostics.csv            # Pooled prediction scores, labeled separately from fold means
  experiment_metadata.json       # Protocol, data/code hashes, versions, timings and reload checks
  figures/
    baseline_vs_tuned.png
    prediction_errors.png
    tree_first_levels.png
artifacts/regression/
  decision_tree_baseline_pipeline.joblib
  decision_tree_tuned_pipeline.joblib
```

The tree picture shows only its first levels. Numerical split thresholds are in the pipeline's **scaled units**, not raw days or guest counts. Leaf/node values predict ADR in its original units.

## Verified run

The complete experiment ran successfully on 63,125 eligible training bookings using the same fold assignments as the existing regression baseline. These are validation results, not test results:

| Configuration | Mean MAE | Mean RMSE | RMSE fold standard deviation | Mean R² |
| --- | ---: | ---: | ---: | ---: |
| Baseline | 10.8951 | 21.9684 | 1.0429 | 0.6758 |
| Tuned | 11.3917 | 19.6890 | 0.4517 | 0.7405 |

Selected settings: `max_depth=20`, `min_samples_leaf=5`, `min_samples_split=2`. Tuning reduced RMSE, our selection metric, while MAE became slightly worse. It did not improve every metric.

The baseline's mean training RMSE was 2.85 versus validation RMSE 21.97. The tuned tree's training RMSE was 12.38 versus validation RMSE 19.69: it memorized less and generalized better by the RMSE criterion. The full-training baseline has 26,868 leaves; the tuned tree has 5,113.

All 29 project tests passed. Both saved pipelines also loaded and predicted successfully in a separate Python process. Input and source hashes matched the experiment metadata. The complete run took about 21 minutes with one worker on this machine; other machines and worker counts can differ. The reports and fitted files already exist, so rerun training only when you want to regenerate them.

In `results.csv`, MAE/MSE/RMSE/R² are **mean fold scores**. Their `_std` columns describe fold variation. `train_` columns are mean training-fold scores. `fit_seconds` is the mean selected pipeline fit time per fold; `search_seconds` includes all candidate fits and the full-training refit. Pooled out-of-fold scores belong in their separately labeled diagnostic table.

Rerunning the script replaces only its own reports and these two tree artifacts. Fitted artifacts are ignored by Git under the existing rules: regenerate them locally for the demo, and omit them from the submission ZIP as required.

For later prediction, run Python from the project root so the existing cleaner class can be imported:

```python
import joblib
import pandas as pd
from src.preprocessing.regression.preprocessing import PREDICTOR_COLUMNS

pipeline = joblib.load("artifacts/regression/decision_tree_tuned_pipeline.joblib")
bookings = pd.read_csv("data/preprocessed/train.csv", dtype=str, keep_default_na=False)
example = bookings.loc[
    pd.to_numeric(bookings.StaysInWeekendNights)
    + pd.to_numeric(bookings.StaysInWeekNights) > 0,
    PREDICTOR_COLUMNS,
].head(1)
print(pipeline.predict(example))
```

This example demonstrates loading and predicting; it is not final test evaluation. The artifact expects the existing regression input contract, including canonical country codes used in shared preparation. Broader architecture and country-normalization changes remain deferred to the team.
