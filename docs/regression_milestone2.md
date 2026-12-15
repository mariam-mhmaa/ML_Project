# Regression Milestone 2: Ridge, Random Forest and PCA

This covers the Ridge and Random Forest experiments and the PCA comparison. Both
models predict ADR. Each has a baseline configuration and a tuned configuration.
Ridge is also run on PCA features to see if PCA helps.

Script: `src/regression/ridge_random_forest.py`

Maintenance update: numeric imputation now uses the shared TrainingMedianImputer
implementation. The existing regression missingness indicator and feature order
are preserved. The training-only impact audit found exactly identical processed
training/validation matrices in every fold and on the full training data, so no
regression search rerun is required for this implementation change. Evidence:
`outputs/preprocessing/child_imputation_impact.json`.

## How the experiments are compared

- Same 63,125 training bookings, 23 inputs and preprocessing pipeline as the
  Milestone 1 regression baseline (see [regression_milestone1.md](regression_milestone1.md)).
  After one-hot encoding, the 23 inputs become 606 columns.
- Same grouped 5-fold cross-validation as Milestone 1 (`GroupKFold`, seed 42).
  Bookings with identical inputs stay in the same fold. The Decision Tree
  experiment uses the same folds.
- Tuning uses `GridSearchCV`, which tries every setting in the grid on the 5
  folds. The setting with the lowest mean RMSE is kept. MAE, MSE and R² are
  recorded too.
- Scores are averages over the 5 folds. Training time is the average time to fit
  one fold.

## Search space and best settings

| Model | Baseline | Tried | Best |
| --- | --- | --- | --- |
| Ridge | `alpha` 1 | `alpha` 0.01, 0.1, 1, 10, 100, 1000 | `alpha` 1 |
| Ridge + PCA | - | `n_components` 10, 20, 30, 40, 60, 80, 100, 150, 200 and `alpha` 0.01, 0.1, 1, 10, 100, 1000 | `n_components` 200, `alpha` 10 |
| Random Forest | `n_estimators` 100, `max_features` 1.0, `min_samples_leaf` 1 | `n_estimators` 200, `max_features` 0.2, 0.3, 0.5, 1.0 and `min_samples_leaf` 1, 2, 4 | `n_estimators` 200, `max_features` 0.3, `min_samples_leaf` 1 |

When a model has more than one setting, every combination was tried: 54 for
Ridge + PCA (9 × 6) and 12 for the Random Forest (4 × 3). There is no Ridge +
PCA baseline, because PCA by default keeps all components, which is the same as
plain Ridge.

`n_estimators` is fixed at 200 and not searched, because more trees never make
the average worse, only slower.

## Results

| Configuration | MAE (EUR) | MSE | RMSE (EUR) | RMSE std | R² | Fit time per fold |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Ridge, baseline | 14.55 | 443.80 | 21.05 | 0.71 | 0.703 | 1.4 s |
| Ridge, tuned | 14.55 | 443.80 | 21.05 | 0.71 | 0.703 | 1.4 s |
| Ridge + PCA, tuned | 14.71 | 455.10 | 21.32 | 0.61 | 0.696 | 1.3 s |
| Random Forest, baseline | 8.69 | 257.22 | 16.03 | 0.53 | 0.828 | 31.1 s |
| Random Forest, tuned | 8.54 | 225.19 | 15.00 | 0.30 | 0.849 | 28.3 s |

![RMSE and R² of all five configurations](../outputs/regression/ridge_rf/comparison.png)

The Random Forest is clearly better. It is off by about 8.5 EUR per night on
average and explains 85% of the variation in ADR. Ridge is off by about 14.5 EUR
and explains 70%. Price depends on combinations, for example the summer price
rise is bigger for some room types than others. A tree can split on room type
and then on month, but Ridge can only add a fixed amount for each column.

By CV RMSE, the tuned Random Forest is the better of these two models. The final
regression model is picked when all three regression models are compared, and
only that model is scored once on `test.csv`.

## Tuning

| Ridge `alpha` | 0.01 | 0.1 | 1 | 10 | 100 | 1000 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| CV RMSE (EUR) | 21.09 | 21.08 | 21.05 | 21.12 | 21.54 | 23.50 |

For Ridge, the best alpha was 1, which is the default, so tuning changed nothing.
With 63,125 bookings and 606 columns the plain model is not overfitting, so a
stronger penalty does not help. Alpha 100 and 1000 made it worse.

CV RMSE (EUR) for the 12 Random Forest settings (all with 200 trees):

| `max_features` | leaf 1 | leaf 2 | leaf 4 |
| --- | ---: | ---: | ---: |
| 0.2 | 15.19 | 15.54 | 16.16 |
| 0.3 | 15.00 | 15.24 | 15.76 |
| 0.5 | 15.05 | 15.15 | 15.63 |
| 1.0 | 16.02 | 16.15 | 16.46 |

For the Random Forest, tuning lowered RMSE from 16.03 to 15.00 EUR, and the
spread between folds went from 0.53 to 0.30. `max_features` mattered most.
1.0 (the default) was the worst value: every tree can look at all columns, so
the trees come out alike and make the same mistakes. With 0.3 the trees are more
different and their errors cancel out when averaged. Bigger leaves (2 or 4) were
always worse. The fold-by-fold scores are in the `search_*.csv` files.

## PCA with Ridge

PCA is a step between the preprocessing and Ridge, so it is refit on the
training folds in every round. The number of components and alpha were searched
together (9 × 6 = 54 settings). The RMSE below is at the best alpha (10).

| Components | Explained variance | CV RMSE (EUR) |
| ---: | ---: | ---: |
| 10 | 64.0% | 32.32 |
| 20 | 87.4% | 29.57 |
| 30 | 92.9% | 27.96 |
| 40 | 96.0% | 25.35 |
| 60 | 98.0% | 23.64 |
| 80 | 98.8% | 22.18 |
| 100 | 99.2% | 21.83 |
| 150 | 99.6% | 21.42 |
| 200 | 99.8% | 21.32 |
| no PCA (606 columns) | 100% | 21.05 |

![PCA explained variance and Ridge RMSE with and without PCA](../outputs/regression/ridge_rf/pca_ridge.png)

We kept the number of components with the lowest CV RMSE, which was 200
components (99.8% of the variance). The error went down every time more
components were kept. We did not go above 200, because that just moves back
toward all 606 columns, which is Ridge without PCA.

Even at 99.8% of the variance, Ridge with PCA is a bit worse than plain Ridge
(21.32 vs 21.05), so we use Ridge without PCA. PCA keeps the directions where the
inputs spread out the most, but it never looks at ADR. One-hot columns like a
rare room type have very little variance, so PCA drops them first, even though
room type, agent and country are strong price signals.

## Leakage

- Same 23 booking-time inputs as Milestone 1. Outcome columns like `IsCanceled`
  and `ReservationStatus` are left out.
- Imputation, scaling, encoding and PCA are all pipeline steps, so `GridSearchCV`
  refits them on the 4 training folds in every round. The validation fold is
  never used to fit them.
- Grouped folds keep identical bookings in the same fold.
- All settings are chosen by cross-validation on `train.csv`. `test.csv` is
  never opened.
- The PCA in the left plot is fitted on all training rows only to draw the
  curve, and it gives no score. The same goes for the final refit of each tuned
  pipeline.

## How to run

```powershell
python src/regression/ridge_random_forest.py
```

Tables and plots go to `outputs/regression/ridge_rf/`. `results.csv` has one row per configuration and
`search_*.csv` has every setting tried.

The three tuned pipelines (`ridge_tuned.joblib`, `ridge_pca_tuned.joblib` and
`random_forest_tuned.joblib`) are refit on all training rows and saved in
`artifacts/regression/`. Each one includes all the preprocessing and takes the
23 normal booking columns.
