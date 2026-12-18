# Booking cancellation prediction
**CSE382 — Introduction to Machine Learning | Milestone 2 | Member 2**

City Hotel (H2) dataset — Technical report handoff — 18 December 2026

## 1. Contribution and main finding

The objective is to predict whether a City Hotel booking will eventually be canceled (`IsCanceled=1`, including no-shows), using information assumed to be available when the booking is created.

Member 2 carried the Milestone 1 Random Forest baseline into Milestone 2, tuned it to reduce overfitting, implemented and tuned Logistic Regression, and compared Logistic Regression on the original encoded, PCA and LDA representations.

**Recommended Member 2 candidate: tuned Random Forest.** It achieved mean development CV F1 = **81.856%**, accuracy = 85.13% and ROC-AUC = 0.93356. Its train–validation F1 gap fell from 18.60 to 8.88 percentage points (pp). This is a development result, not a final test score or the team-wide winner.

![Development workflow](../outputs/classification/milestone2/comparison/00_workflow.svg)

*Figure 1. Shared dataset, fixed grouped cross-validation, fold-local preprocessing, tuning and frozen-model refit. The independent test set remains reserved.*

Evidence: [methodology](classification_milestone2.md), [combined measured results](../outputs/classification/milestone2/comparison/report_metrics.csv), [experiment freeze](../outputs/classification/milestone2/comparison/development_freeze.json).

## 2. Data, preprocessing and leakage prevention

**Shared data:** H2 contains 79,330 source bookings. Cleaning removed 167 zero-guest rows and one ADR outlier, leaving 79,162 rows. The fixed split contains 63,329 development bookings (26,462 canceled, 41.78%; 36,867 not canceled) and 15,833 reserved test bookings.

**Feature selection:** 23 raw predictors are retained: 14 numeric and nine categorical. All 23 are required at inference even when the classifier receives fewer transformed dimensions.

- Numeric: LeadTime; ArrivalDateYear; ArrivalDateWeekNumber; ArrivalDateDayOfMonth; StaysInWeekendNights; StaysInWeekNights; Adults; Children; Babies; IsRepeatedGuest; PreviousCancellations; PreviousBookingsNotCanceled; RequiredCarParkingSpaces; TotalOfSpecialRequests.
- Categorical: ArrivalDateMonth; Meal; Country; MarketSegment; DistributionChannel; ReservedRoomType; Agent; Company; CustomerType.

| Excluded variable(s) | Reason |
|---|---|
| ReservationStatus; ReservationStatusDate | Direct outcome and outcome-related timing. |
| AssignedRoomType; BookingChanges | Room assignment and changes may occur after booking. |
| DaysInWaitingList | Completed waiting time may be unknown at booking creation. |
| DepositType; ADR | Transaction-derived fields; availability at booking creation is uncertain. |

| Pipeline choice | Justification |
|---|---|
| Strip whitespace; normalize country aliases TMP → TLS, CN → CHN; Country missing → Unknown; Agent/Company NULL → NotApplicable. | Consistent categories; IDs are categorical, not ordered numbers. |
| Train-fold median for numeric missing values (Children median = 0). | Prevent validation information from influencing imputation. |
| One-hot encode nine categorical inputs; ignore unseen categories. | Avoid imposing arbitrary category order; support new bookings. |
| RF: no numeric scaling; LR family: StandardScaler on numeric values only. | Trees use splits; LR regularization and reductions benefit from scaling. Binary indicators remain 0/1 to avoid amplifying rare categories. |
| PCA/LDA: dense encoded representation, then fold-local reduction. | Allows the fitted projection and classifier to be saved together. |

The 9 categorical inputs produce 591 indicators on the full development fit; 14 + 591 = **605 dimensions** (568–574 in individual folds). Use five fixed stratified grouped folds, seed 42: identical selected predictor vectors stay together, even if labels conflict. Fit every learned transformation using training-fold data only. LDA sees training-fold labels only. Select by mean canceled-class F1, with a fixed default 0.5 decision threshold.

**Leakage limitation:** booking-creation snapshots are unverified; retained mutable fields and historical counts are assumed available then. See Section 8 and the [Milestone 1 feature audit](classification_milestone1.md).

## 3. Models, tuning and chosen settings

**Random Forest (RF).** The ensemble can capture nonlinear feature interactions. The untuned baseline has very high training F1 (99.08%), motivating capacity and sampling controls. RandomizedSearchCV explores 40 of 69,120 possible combinations (200 five-fold fits), avoiding an exhaustive grid.

| Hyperparameter | RF search space | Baseline | Tuned winner |
|---|---|---|---|
| n_estimators | 100, 150, 200, 300 | 100 | 300 |
| max_depth | 8, 12, 16, 24, 32, None | None | 32 |
| min_samples_split | 2, 5, 10, 20 | 2 | 5 |
| min_samples_leaf | 1, 2, 5, 10, 20 | 1 | 2 |
| max_features | sqrt, log2, 0.1, 0.2 | sqrt | 0.1 |
| criterion | gini, entropy | gini | gini |
| max_samples | None, 0.65, 0.85 | None | 0.85 |
| class_weight | None, balanced | None | balanced |
| ccp_alpha | 0, 0.00001, 0.0001 | 0 | 0 |

Bootstrap remains enabled. A finite depth, larger minimum samples and only 10% of features considered at each split constrain individual trees and encourage diversity. Sampling 85% of rows with replacement adds diversity; 300 trees stabilize ensemble estimates. Balanced weighting increases attention to the minority cancellation class. The selected combination had the highest measured F1; the experiment does not isolate each parameter's causal effect.

**Logistic Regression (LR).** A linear log-odds classifier provides a simpler comparison with RF. GridSearchCV uses C ∈ {0.001, 0.01, 0.1, 1, 10, 100}, L1/L2, and no weighting/balanced weighting; solver liblinear, max_iter=2000. C is inverse regularization strength. PCA additionally tests component counts 10, 25, 50, 100, 200; LDA has only one possible component for a binary target.

| Configuration | C | Penalty | Weight | Candidates / fits |
|---|---:|---|---|---:|
| LR baseline | 1 | L2 | None | Fixed |
| LR tuned | 0.1 | L2 | Balanced | 24 / 120 |
| LR + PCA (200) | 0.1 | L2 | Balanced | 120 / 600 |
| LR + LDA (1) | 0.001 | L1 | Balanced | 24 / 120 |

L2 shrinks coefficients; L1 can zero coefficients. The grid is small enough for exhaustive evaluation. **208 candidate configurations and 1,040 search CV fits** were performed across RF, LR and the two reduction experiments, excluding baseline evaluations and fixed-setting refits. The winners are the best measured within the tested spaces, not global optima.

Evidence: [search overview and winners](../outputs/classification/milestone2/comparison/search_overview.csv), [pipeline and search definitions](../src/classification/model_pipelines.py).

## 4. Classification results

All entries are five-fold development validation means. Accuracy, precision, recall and F1 are percentages; precision/recall/F1 concern class 1 (canceled). F1 SD is the population standard deviation across five folds in percentage points, not a confidence interval. AP is average precision (a PR summary), not a claim of trapezoidal PR-AUC.

| Configuration | Acc. % | Prec. % | Recall % | F1 % | F1 SD pp | ROC-AUC | AP |
|---|---:|---:|---:|---:|---:|---:|---:|
| RF baseline | 84.70 | 86.21 | 75.47 | 80.476 | 0.650 | 0.92782 | 0.91191 |
| RF tuned | **85.13** | 83.53 | 80.26 | **81.856** | 0.534 | **0.93356** | **0.91824** |
| LR baseline | 80.96 | 80.07 | 72.49 | 76.083 | 0.793 | 0.89466 | 0.87348 |
| LR tuned | 80.66 | 75.60 | 79.33 | 77.409 | 0.864 | 0.89405 | 0.86916 |
| LR + PCA | 80.56 | 75.47 | 79.23 | 77.294 | 0.794 | 0.89354 | 0.86850 |
| LR + LDA | 79.74 | 73.26 | **81.12** | 76.986 | 0.494 | 0.88960 | 0.86522 |

![Mean validation F1](../outputs/classification/milestone2/comparison/01_validation_f1.svg)

*Figure 2. Mean canceled-class F1 for all six configurations, with descriptive fold variability.*

**Decision:** prioritize F1 rather than accuracy alone because the positive class is the operational cancellation risk and F1 balances positive-class precision and recall. Tuned RF is 4.45 pp ahead of tuned LR in mean F1. LR + LDA has the highest recall but substantially lower precision, illustrating why recall alone was not used for selection. No threshold tuning or probability calibration was performed.

Evidence: [full metrics table](../outputs/classification/milestone2/comparison/report_metrics.csv), [fold scores and verified refit metrics](../outputs/classification/milestone2/comparison/verified_refit_metrics.csv); ROC curves: [RF tuned](../outputs/classification/milestone2/random_forest/tuned/roc_curve.png), [LR tuned](../outputs/classification/milestone2/logistic_regression/tuned/roc_curve.png).

## 5. Baseline versus tuned: overfitting and time

![Training versus validation F1](../outputs/classification/milestone2/comparison/03_generalization.svg)

*Figure 3. Training and validation F1; their difference is a descriptive generalization gap.*

| Configuration | Train F1 % | Val. F1 % | Gap pp | Fit/fold s | Full refit s | Search min |
|---|---:|---:|---:|---:|---:|---:|
| RF baseline | 99.08 | 80.48 | 18.60 | 6.87 | 47.73 | — |
| RF tuned | 90.73 | 81.86 | 8.88 | 9.31 | 65.38 | 21.93 |
| LR baseline | 77.49 | 76.08 | 1.41 | 3.12 | 10.48 | — |
| LR tuned | 78.20 | 77.41 | 0.79 | 2.73 | 8.08 | 18.03 |
| LR + PCA | 78.09 | 77.29 | 0.79 | 12.29 | 36.85 | 93.35 |
| LR + LDA | 78.06 | 76.99 | 1.08 | 8.37 | 100.82 | 9.59 |

**RF:** tuning increased validation F1 by 1.38 pp while reducing the generalization gap by 52.3% relative. The reduced train score and improved validation score are consistent with lower overfitting; the larger RF remains slower to fit.

**LR:** tuning increased validation F1 by 1.33 pp and recall by 6.84 pp while sacrificing 4.48 pp precision. At C=1 with L2, changing only class_weight to balanced raised F1 from 0.760831 to 0.773117; setting C=0.1 afterward produced 0.774094. Class weighting explains most of the gain in that controlled comparison.

Mean fit/fold and search times are historical measured stages; full refit is the final 63,329-row pipeline training time. They are not interchangeable benchmarks. Hardware, workers and caching affect timings. Inference latency and memory were not measured; reduced dimensions do not imply faster end-to-end prediction.

## 6. Confusion matrices and operational interpretation

![Pooled OOF confusion matrices](../outputs/classification/milestone2/comparison/04_confusion_matrices.svg)

*Figure 4. Pooled out-of-fold confusion matrices for all 63,329 development bookings. Rows are actual class; columns are predicted class; these are not holdout-test matrices.*

| Configuration | TN | FP | FN | TP |
|---|---:|---:|---:|---:|
| RF baseline | 33,672 | 3,195 | 6,492 | 19,970 |
| RF tuned | 32,677 | 4,190 | 5,224 | 21,238 |
| LR baseline | 32,092 | 4,775 | 7,280 | 19,182 |
| LR tuned | 30,088 | 6,779 | 5,470 | 20,992 |
| LR + PCA | 30,050 | 6,817 | 5,497 | 20,965 |
| LR + LDA | 29,030 | 7,837 | 4,995 | 21,467 |

**Interpretation:** a false negative is a canceled booking that the model misses; a false positive is an unnecessary cancellation alert. RF tuning detected 1,268 more canceled bookings at the cost of 995 additional false alarms, reducing missed cancellations by 19.53%. LR tuning reduced missed cancellations by 24.86% while increasing false alarms by 2,004. LDA detected 229 more cancellations than tuned RF, but created 3,647 extra false alarms. Tuned RF provides the strongest F1 balance within this comparison; real business costs are needed to justify a cost-sensitive threshold instead.

The pooled confusion counts and unweighted averages across folds are different aggregations, so metrics computed directly from these totals may differ slightly from the table in Section 4.

## 7. Dimensionality reduction: original vs PCA vs LDA

PCA is unsupervised and projects centered encoded features onto orthogonal directions of greatest variance (randomized SVD, seed 42). LDA is supervised and finds a direction that separates the two classes relative to within-class dispersion (SVD); binary classification allows at most one discriminant component.

![PCA components, retained variance and validation F1](../outputs/classification/milestone2/comparison/05_pca_tradeoff.svg)

*Figure 5. Cumulative explained variance from the full-development PCA fit and the best mean validation F1 for each separately tuned component count.*

| PCA components | Explained variance % | Best CV F1 % |
|---:|---:|---:|
| 10 | 66.28 | 64.125 |
| 25 | 90.55 | 75.549 |
| 50 | 97.23 | 76.770 |
| 100 | 99.19 | 77.287 |
| 200 | 99.79 | **77.294** |

**Choice:** retain 200 components because it won under the agreed F1 criterion and preserves 99.79% variance. The 100-component configuration is only 0.0072 pp below that winner, making it a possible compact alternative, but it was not separately frozen or refitted. Variance retention does not guarantee class information retention.

| Tuned LR representation | Dimensions | Reduction | CV F1 % | F1 loss pp |
|---|---:|---:|---:|---:|
| Original encoded | 605 | 0% | 77.409 | — |
| PCA | 200 | 66.94% | 77.294 | 0.116 |
| LDA | 1 | 99.83% | 76.986 | 0.423 |

LDA compresses the encoded inputs to one learned score, not one selected raw feature; it does not have a PCA-style explained-variance figure. It favors recall over precision. Neither reduction improved validation F1 over tuned original LR or reduced measured full-pipeline refit time. All 23 raw inputs remain necessary. This is an LR comparison only; the project-wide requirement to compare a second supervised model with and without PCA must be covered elsewhere in the team report.

Evidence: [PCA trade-off data](../outputs/classification/milestone2/comparison/pca_component_tradeoff.csv), [LR representation data](../outputs/classification/milestone2/comparison/report_lr_representations.csv).

## 8. Reproducibility, requirements and final handoff

**Verification:** the six selected configurations were replayed using final shared preprocessing, Python 3.14.4, scikit-learn 1.9.1 (pandas 3.0.3, NumPy 2.4.6, joblib 1.6.0). All 26 repository tests passed; 30 selected-setting CV fits, six full-development fits and six reload checks succeeded. All 379,974 validation class predictions matched the earlier runs, with maximum absolute probability difference 4.44 × 10⁻¹⁶. These are repository-recorded results, not a new test run performed for this report.

The saved pipelines include preprocessing and the model, plus fitted PCA/LDA where relevant. They are stored locally under `artifacts/classification/milestone2_shared/` and intentionally excluded from Git and the final ZIP per the project specification. Regenerate them with the pinned environment from the repository root:

```text
python -m pip check
python -m unittest discover -s tests -v
python -m src.classification.refit_frozen --jobs 4
```

**Requirements coverage:** the Member 2 results cover the RF ensemble and LR baseline/tuned comparison; documented search spaces, selected settings and CV metrics; pooled confusion matrices and ROC-AUC/AP; train timing; original/PCA/LDA LR comparison, PCA variance and justification; and fitted pipeline verification. See CSE382 Project Description, §§8–9, 11–12, 16–17 and Milestone 2.

**Remaining team actions (not Member 2 results):** combine Member 2's frozen candidates with the third classification model and confirm the winner using the common selection rule. Check the two-supervised-model PCA requirement; only LR is covered here. Coordinate the untouched holdout evaluation, report independent test metrics, and demonstrate inference from saved artifacts. Do not use final test outcomes to retune or select hyperparameters.

The search and reported tuned CV use the same development folds, so their outcomes may be optimistically biased. Report them as validation estimates; no independent test, statistical significance, production deployment, or inference-speed claim is made. The outer split groups complete source rows, not selected predictor vectors; audit selected-input overlap across that split during final evaluation. Booking-time snapshot limitations remain.

**Source files for the final report:** [full technical evidence and diagrams](classification_milestone2_results.md); [methodology and commands](classification_milestone2.md); [preprocessing audit](classification_preprocessing_integration.md); [verified refit manifest](../outputs/classification/milestone2_shared/integration/refit_manifest.json); [comparison figures and CSVs](../outputs/classification/milestone2/comparison/). Dataset reference: António, Almeida and Nunes, *Hotel booking demand datasets*, Data in Brief 22 (2019), 41–49.

Source snapshot: repository main commit `c4ccdcc7ee0087c9e3ee3777c4b1a3413f3b0070`. All model scores and figures are from committed evidence, not estimates.
