# Milestone 2 — Classification results and findings (Member 2)

**Status:** All six classification configurations trained and validated using the final preprocessing pipeline. All six full-development model artifacts were saved and reload-verified. This report covers Random Forest (RF), Logistic Regression (LR), and LR with PCA/LDA. Team-wide selection and reserved test evaluation remain pending.

## Executive summary

- **Best development classifier:** tuned RF, F1 = 0.818559 (81.86%), accuracy = 85.13%, ROC-AUC = 0.93356.
- RF tuning improved validation F1 by 1.38 percentage points (pp) and reduced the train–validation F1 gap from 18.60 to 8.88 pp (52.3% relative reduction).
- LR tuning improved F1 from 76.08% to 77.41%, mostly through balanced class weighting. Accuracy and precision decreased slightly and substantially, respectively, in exchange for better recall.
- PCA (200 components) retained 99.79% of preprocessed variance with a 0.116 pp F1 loss versus tuned LR. At 100 components, the best search configuration was only 0.0072 pp below the 200-component winner.
- LDA compressed 605 encoded dimensions into one discriminant score, losing only 0.423 pp F1 versus tuned LR. It produced the highest recall but lowest precision among the six runs.
- All selected settings were chosen using development cross-validation only. The team must confirm the frozen candidates before independent holdout evaluation.

## 1. Data and reproducible protocol

![Development workflow](../outputs/classification/milestone2/comparison/00_workflow.svg)

The H2 hotel booking dataset has 79,330 source rows. The shared Milestone 1 cleaning removed 167 bookings with zero guests and one ADR outlier, leaving 79,162 rows. The shared split contains 63,329 development rows and 15,833 reserved test rows. The development set has 26,462 canceled bookings (41.78%) and 36,867 non-canceled bookings (58.22%). The positive class is IsCanceled=1 (including no-shows).

The classification feature list and booking-creation prediction assumption were retained from Milestone 1. Target leakage risks were addressed by excluding ReservationStatus, ReservationStatusDate, AssignedRoomType, BookingChanges, DaysInWaitingList, DepositType and ADR. The actual historical availability of all retained features at booking creation has not been established from snapshots, so the deployment-time assumption remains a limitation.

The same five stratified grouped folds are reused across all six experiments. Identical selected predictor vectors stay together within development CV, even when their labels differ. The outer shared split instead groups complete source rows: selected-feature overlap across the outer split remains possible and must be audited during coordinated test evaluation. No test set was used to fit or choose the reported models.

The preprocessing pipeline normalizes country codes, whitespace and missing categorical values, then applies one-hot encoding with unknown categories ignored. Numerical missing values are filled using medians fitted on the training portion of each fold; the four missing Children values receive the learned median of zero. There are 14 numerical and nine categorical predictors. The nine categorical attributes expand to 591 indicators on the full-development fit, giving 605 encoded dimensions (568–574 in individual folds). RF leaves numerical features unscaled; all LR variants standardize numerical features after imputation. One-hot indicators remain on the 0/1 scale, avoiding amplification of rare categories; this weighting also influences PCA variance. PCA and LDA use dense encoded matrices. The imputer, encoder, scaler and reduction are fitted separately inside each training fold; LDA uses only that fold's labels. All 23 raw inputs are still needed at inference.

Primary selection metric: mean cancellation-class F1, with fixed seed 42 and default decision threshold 0.5. Accuracy, positive-class precision/recall, ROC-AUC, average precision (AP), population standard deviation across folds (recomputed from saved folds), pooled out-of-fold (OOF) confusion matrices and full-pipeline fit time are reported. AP is the step-weighted precision-recall summary, not necessarily trapezoidal PR-AUC. After model selection, each selected configuration is evaluated on the same five folds and fitted on all development rows. The complete fitted pipeline is saved and reload-verified locally.

## 2. Model settings and optimization

### Random Forest

RF is an ensemble of trees trained on bootstrap samples with randomized feature subsets. It captures nonlinear relationships and interactions. The Milestone 1 RF baseline used 100 trees, unlimited depth, min split 2, min leaf 1, sqrt feature selection, Gini, no class weighting, no extra pruning, full-size bootstrap sample. It was reproduced exactly in mean validation F1 (0.8047604074).

RandomizedSearchCV sampled 40 distinct candidate settings from the 69,120-value Cartesian product (200 CV fits). All nine search parameters are listed below; bootstrap remained enabled, seed and workers fixed for reproducibility/execution.

| Parameter | Tested values | Selected |
|---|---|---|
| n_estimators | 100, 150, 200, 300 | 300 |
| max_depth | 8, 12, 16, 24, 32, None | 32 |
| min_samples_split | 2, 5, 10, 20 | 5 |
| min_samples_leaf | 1, 2, 5, 10, 20 | 2 |
| max_features | sqrt, log2, 0.1, 0.2 | 0.1 |
| criterion | gini, entropy | gini |
| max_samples | None, 0.65, 0.85 | 0.85 |
| class_weight | None, balanced | balanced |
| ccp_alpha | 0, 0.00001, 0.0001 | 0 |

### Logistic Regression and reduction

LR models the log-odds of cancellation as a linear combination of the transformed features. C is inverse regularization strength; L1 can set coefficients to zero, while L2 shrinks them. With the pinned scikit-learn version, l1_ratio=0 denotes L2 and 1 denotes L1. The solver is liblinear, max_iter=2000.

All LR searches use C = 0.001, 0.01, 0.1, 1, 10, 100; L1/L2; class_weight None/balanced. PCA additionally searches 10, 25, 50, 100, 200 components (randomized SVD, seed 42). LDA uses SVD and one discriminant component, since two classes allow at most one. Its projection is supervised; PCA is unsupervised and preserves variance, not necessarily class information.

| Experiment | Representation | C | Regularization | Class weights | Candidates / CV fits |
|---|---|---:|---|---|---:|
| LR baseline | Original | 1 | L2 | None | Fixed |
| LR tuned | Original | 0.1 | L2 | Balanced | 24 / 120 |
| LR + PCA | 200 components | 0.1 | L2 | Balanced | 120 / 600 |
| LR + LDA | 1 component | 0.001 | L1 | Balanced | 24 / 120 |

Total: 208 candidate configurations, 1,040 search CV fits, plus baseline/final configuration evaluations and full-development refits. The search spaces are finite; the results are the best measured within them, not proven global optima.

![Search score distributions](../outputs/classification/milestone2/comparison/07_search_scores.svg)

## 3. Classification performance

All scores below are five-fold development means; F1 SD is population standard deviation, not a confidence interval. The final six-configuration run reproduced every recorded validation F1 and predicted class, with a maximum absolute probability difference of 4.44×10⁻¹⁶. The reported accuracy, precision, recall, ROC-AUC, AP, training scores and plots use the recorded experiment metrics; no new training-set scores or ranking metrics are claimed from the verification replay. Percentages are rounded for readability.

| Model | Accuracy % | Precision % | Recall % | F1 % | F1 SD (pp) | ROC-AUC | AP |
|---|---:|---:|---:|---:|---:|---:|---:|
| RF baseline | 84.70 | 86.21 | 75.47 | 80.476 | 0.650 | 0.92782 | 0.91191 |
| RF tuned | **85.13** | 83.53 | 80.26 | **81.856** | 0.534 | **0.93356** | **0.91824** |
| LR baseline | 80.96 | 80.07 | 72.49 | 76.083 | 0.793 | 0.89466 | 0.87348 |
| LR tuned | 80.66 | 75.60 | 79.33 | 77.409 | 0.864 | 0.89405 | 0.86916 |
| LR + PCA | 80.56 | 75.47 | 79.23 | 77.294 | 0.794 | 0.89354 | 0.86850 |
| LR + LDA | 79.74 | 73.26 | **81.12** | 76.986 | 0.494 | 0.88960 | 0.86522 |

![Validation F1](../outputs/classification/milestone2/comparison/01_validation_f1.svg)

![Metric comparison](../outputs/classification/milestone2/comparison/02_validation_metrics.svg)

### RF tuning findings

RF's validation F1 increased 1.38 pp; accuracy, recall, ROC-AUC and AP also improved. Precision fell 2.69 pp as the tuned model predicted more cancellations. The pooled OOF result detects 1,268 additional cancellations with 995 additional false alarms. Train F1 fell from 99.08% to 90.73% while validation F1 rose, consistent with reduced overfitting. Constraints on depth and minimum sample counts, bootstrap subsampling and class weighting plausibly contributed; a randomized multi-parameter search does not isolate causality.

Nine of 40 RF candidates exceeded the baseline F1. The third-ranked candidate (150 trees, F1=0.816219, gap=0.046216, mean search fit 5.82 s) is a possible resource-efficient alternative. It was not separately evaluated/refitted. Retain the rank-1 configuration under the pre-agreed F1 rule.

### LR tuning findings

LR tuning increased F1 by 1.326 pp and recall by 6.840 pp, while accuracy fell 0.306 pp and precision fell 4.475 pp. ROC-AUC was essentially unchanged (-0.000607). At C=1, L2, changing only class weight raised F1 from 0.760831 to 0.773117; changing C to 0.1 afterward raised it to 0.774094. This supports the conclusion that class weighting explains most of the gain along that controlled comparison. All top five search candidates were balanced. C=0.001 with L1 performed poorly on original features, consistent with excessive regularization. L2 at C=0.1 was faster than the near-tied high-C L1 configurations. Keep the original LR grid winner; no additional tuning required for this scope.

### Generalization and timing

![Training and validation F1](../outputs/classification/milestone2/comparison/03_generalization.svg)

| Model | Train F1 % | Validation F1 % | Gap (pp) | Mean fit/fold (s)* | Full refit (s) | Search (min)* |
|---|---:|---:|---:|---:|---:|---:|
| RF baseline | 99.08 | 80.48 | 18.60 | 6.87 | 47.73 | — |
| RF tuned | 90.73 | 81.86 | 8.88 | 9.31 | 65.38 | 21.93 |
| LR baseline | 77.49 | 76.08 | 1.41 | 3.12 | 10.48 | — |
| LR tuned | 78.20 | 77.41 | 0.79 | 2.73 | 8.08 | 18.03 |
| LR + PCA | 78.09 | 77.29 | 0.79 | 12.29 | 36.85 | 93.35 |
| LR + LDA | 78.06 | 76.99 | 1.08 | 8.37 | 100.82 | 9.59 |

*Mean fit/fold and search duration come from the recorded optimization/evaluation runs. Full refit time is the measured fit of the selected configuration on all 63,329 development rows using the final pipeline. These are different stages, not directly interchangeable benchmarks.*

A low train–validation gap is not sufficient to select a classifier: LR has a smaller gap but lower validation F1 than RF, consistent with lower model flexibility on this task. Reduced classifier dimensions do not imply lower full-pipeline cost, because preprocessing and the reduction itself are included. Search-stage times may benefit from caching. Timing varies with hardware, worker count and execution conditions; no inference-speed or memory benchmark was performed.

## 4. Confusion matrices and business interpretation

![OOF confusion matrices](../outputs/classification/milestone2/comparison/04_confusion_matrices.svg)

| Model | TN | FP | FN | TP |
|---|---:|---:|---:|---:|
| RF baseline | 33,672 | 3,195 | 6,492 | 19,970 |
| RF tuned | 32,677 | 4,190 | 5,224 | 21,238 |
| LR baseline | 32,092 | 4,775 | 7,280 | 19,182 |
| LR tuned | 30,088 | 6,779 | 5,470 | 20,992 |
| LR + PCA | 30,050 | 6,817 | 5,497 | 20,965 |
| LR + LDA | 29,030 | 7,837 | 4,995 | 21,467 |

These counts are pooled OOF predictions on the same development rows; pooled metrics can differ slightly from unweighted fold means. RF tuning reduced missed cancellations by 19.53% relative to RF baseline, LR tuning by 24.86% relative to LR baseline. LDA detects 229 more cancellations than tuned RF, but creates 3,647 additional false alarms. Thus highest recall is not equivalent to best F1 or business utility. Cost-sensitive selection and threshold tuning were not performed; real hotel costs would be needed to justify such changes. Weighted model scores are not verified calibrated probabilities.

Individual ROC and PR curves, confusion matrices, fold-level metrics and OOF predictions are stored in each experiment directory (see evidence index below).

## 5. Dimensionality reduction — original vs PCA vs LDA

![Dimensions and runtime](../outputs/classification/milestone2/comparison/06_dimensions_runtime.svg)

| Representation | Classifier dimensions | Reduction | F1 % | F1 change vs tuned LR (pp) | Full-development refit (s) |
|---|---:|---:|---:|---:|---:|
| Original tuned LR | 605 | 0% | 77.409 | — | 8.08 |
| PCA winner | 200 | 66.94% | 77.294 | -0.116 | 36.85 |
| LDA winner | 1 | 99.83% | 76.986 | -0.423 | 100.82 |

### PCA: retained variance and component-count trade-off

![PCA variance and F1](../outputs/classification/milestone2/comparison/05_pca_tradeoff.svg)

| Components | Cumulative variance % | Best mean validation F1 % | Best C |
|---:|---:|---:|---:|
| 10 | 66.28 | 64.125 | 0.001 |
| 25 | 90.55 | 75.549 | 0.01 |
| 50 | 97.23 | 76.770 | 0.01 |
| 100 | 99.19 | 77.287 | 0.01 |
| 200 | 99.79 | 77.294 | 0.1 |

Variance is calculated from the recorded full-development 200-component PCA fit, while F1 comes from separately fitted fold-local projections for each component count. Small numerical differences in independently fitted randomized PCA spectra are possible. 24 components retain 90% variance, 37 retain 95%, 60 retain 98%, and 90 retain 99% in that full fit. Retaining high variance does not guarantee preserving predictive information; the 50-component model still loses F1 despite retaining 97.23% variance. The 100-component candidate nearly matches the 200-component winner with 83.47% dimension reduction and a smaller CV gap (0.337 pp versus 0.794 pp). Retain 200 as the official F1 winner and document 100 as an optional trade-off, not a separately evaluated frozen model.

### LDA: a single supervised projection

LDA uses within-class dispersion and between-class separation to find a discriminant direction. With two classes it produces one scalar score per booking, not one selected original feature. LR learns its decision rule on that score. The close F1 to original LR is consistent with a useful linear class-separating direction. LDA achieved 81.12% recall (highest of the six), 73.26% precision (lowest), and a 1.076 pp train-validation gap. The 24-setting search selected C=0.001, L1 and balanced weights; all 12 balanced candidates ranked ahead of all 12 unweighted candidates. The winner exceeds the second-ranked F1 (0.767885) by 0.198 pp. The minimum C is a search boundary; no global optimum or general superiority of L1 is established. LDA has no PCA-style cumulative input variance claim: its single discriminant axis represents class separation, not retained total input variance.

## 6. Conclusions and limitations

RF tuned is the proposed Member 2 classifier for team comparison under the fixed F1 criterion. The tuned LR is the fastest measured full-development refit and a useful interpretable linear baseline. PCA and LDA show that representation compression can preserve most of the LR predictive performance, but neither improved F1 or measured full-pipeline fit time. PCA offers a performance/compression trade-off, while LDA offers extreme compression with a greater recall/precision trade-off.

The same CV folds are used for hyperparameter selection and reported tuned CV evaluation, so results may be optimistically biased and are not independent test estimates. Fold SD is descriptive; no statistical significance claim is made. The data represent one hotel dataset and historical snapshots are not verified. Duplicate-selected-feature overlap in the reserved outer test is not yet quantified. All 23 raw predictors remain necessary; model input dimensions are not raw feature selection. No new encoding, threshold, inference speed, calibration or additional models were tested. Do not claim a team-wide winner before the Decision Tree comparison and final coordinated holdout evaluation.

## 7. Evidence, reproducibility and handoff

All 26 repository unit tests passed. The final six-model run used Python 3.14.4, pandas 3.0.3, NumPy 2.4.6, scikit-learn 1.9.1 and joblib 1.6.0. It performed 30 selected-configuration validation fits, six full-development fits and six artifact reload checks. The [refit manifest](../outputs/classification/milestone2_shared/integration/refit_manifest.json) records exact fold scores, artifact hashes, timings, environment and source hashes. All 379,974 out-of-fold class predictions agreed with the recorded experiment results; the reserved test set was not evaluated. The technical audit is available separately for reproducibility.

The report generator uses verified selected-configuration F1 and standard deviations, recorded search results and evaluation metrics, and measured final full-fit timings. It validates candidate counts, fold-score agreement, pooled confusion totals and prediction-replay status. The original search data and run summaries remain intact. In the combined CSV, `fit_seconds_mean`, `full_fit_seconds` and `search_seconds` describe the recorded experiment runs; `refit_full_fit_seconds` describes the final fitted pipeline. Optional regeneration: `node tools/build_classification_figures.mjs` (Node.js 18+). See [methodology and commands](classification_milestone2.md).

Evidence index (relative links work in the repository):
- [RF baseline](../outputs/classification/milestone2/random_forest/baseline), [RF tuned](../outputs/classification/milestone2/random_forest/tuned)
- [LR baseline](../outputs/classification/milestone2/logistic_regression/baseline), [LR tuned](../outputs/classification/milestone2/logistic_regression/tuned)
- [PCA](../outputs/classification/milestone2/dimensionality_reduction/pca), [LDA](../outputs/classification/milestone2/dimensionality_reduction/lda)
- [Combined metrics](../outputs/classification/milestone2/comparison/report_metrics.csv), [LR representations](../outputs/classification/milestone2/comparison/report_lr_representations.csv), [PCA trade-off](../outputs/classification/milestone2/comparison/pca_component_tradeoff.csv), [Search overview](../outputs/classification/milestone2/comparison/search_overview.csv), [Terminal logs](../outputs/classification/milestone2/logs)
- [Verified final fold scores and refit timings](../outputs/classification/milestone2/comparison/verified_refit_metrics.csv), [proposed freeze manifest](../outputs/classification/milestone2/comparison/development_freeze.json), [technical verification](classification_preprocessing_integration.md)

### Remaining team actions

Member 3 should confirm the candidate selection and shared test protocol, reproduce or obtain the locally saved frozen pipelines, and compare the Decision Tree alongside these models. Only then open the reserved test set using an agreed evaluation backend. Local fitted models are ignored by Git; the code and settings are committed, and the artifacts must be regenerated if absent. Do not select or tune using final test outcomes. The final-evaluation command requires the verified refit manifest and matching local artifact hashes; it has not been executed.
