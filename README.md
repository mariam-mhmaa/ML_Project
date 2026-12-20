# City Hotel Booking ML Project

An end-to-end Python application for **CSE382 Introduction to Machine Learning** using the City Hotel (H2) booking dataset. It predicts room rates and cancellations, discovers booking segments, and displays the analysis and model comparisons through a local web or desktop interface.

- **Repository:** https://github.com/mariam-mhmaa/ML_Project
- **Previously recorded submission SHA:** `7f59ef1057e15f7c2f9349e57363f724dbcd5fe6`
- **Dataset:** 79,330 bookings, 31 source variables, scheduled arrivals from July 2015 to August 2017. Only H2 is used; H1 is not merged into the experiments.

For a new submission, replace the recorded SHA with the actual submitted source revision, obtained with `git rev-parse HEAD`. The SHA above is the value previously recorded in this repository, not a claim that it includes subsequent changes.

## What is implemented

| Area | Implementation |
| --- | --- |
| Data understanding | Dimensions, types, missing markers, duplicates, category cardinality, ranges, country-code checks, distributions, skewness and outlier investigations. |
| Regression | ADR prediction using Ridge, Random Forest and Decision Tree, each with baseline and tuned configurations. Earlier Linear Regression and dummy references are retained. |
| Classification | Cancellation prediction using Logistic Regression, Random Forest and Decision Tree, each with baseline and tuned configurations, plus an earlier dummy reference. |
| Dimensionality reduction | Ridge with/without PCA; Logistic Regression with original, PCA and LDA features. Transformations are fitted inside the modeling pipelines. |
| Clustering | K-Means, Gaussian Mixture Model (GMM) and agglomerative hierarchical clustering, with baseline/optimized comparisons, parameter searches, profiles, two-dimensional visualizations and dendrograms. |
| Evaluation | Grouped five-fold supervised cross-validation, separate validation comparison tables, frozen configurations and completed final supervised test evaluation. |
| Inference | Saved preprocessing/model pipelines, local artifact regeneration, reload checks and ordinary booking inputs. Application startup loads models rather than training them. |
| Application | Dataset analysis, supervised comparisons, tuning results, clustering views and a booking form returning ADR, cancellation decision/probability, and available K-Means/GMM assignments. |

## Open the application

**Already configured:** double-click `City Hotel - Browser.cmd` or `City Hotel - Desktop.cmd`. Browser mode uses the default browser; desktop mode uses a dedicated Microsoft Edge app window. Both use the same backend and models.

**First-time Windows setup:** install 64-bit Python 3.13 with the Python launcher, clone this repository, and double-click `City Hotel - Setup (optional).cmd`. Setup installs the required packages in a local environment, prepares missing supervised artifacts, restores missing/outdated clustering artifacts and opens the application. Keep its console open during setup. A short checkout path such as `C:\ML_Project` is recommended.

For manual setup, run from PowerShell:

```powershell
git clone https://github.com/mariam-mhmaa/ML_Project.git
cd ML_Project
py -3.13 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe -m pip check
```

Skip cloning or environment creation if already done. Select `.venv\Scripts\python.exe` in VS Code. In the commands below, `python` means this environment's interpreter; use its full relative path if the environment is not activated.

Prepare the inference artifacts once, then launch:

```powershell
python prepare_gui.py
python -m src.clustering.completion restore
python main.py
```

`prepare_gui.py` fits the two validation-selected supervised pipelines on development data and saves them under `artifacts/gui/`. Clustering restoration rebuilds the approved pipelines and checks their assignments against the saved results. These steps can take several minutes. On later launches, only `python main.py` is needed.

Open **http://127.0.0.1:8382/** if the browser does not open automatically. Keep the backend running while using the browser. In **Test a booking**, select **Load example** or enter booking fields, then select **Predict booking**. No CSV upload is needed. The form uses the dataset years 2015-2017 and requires at least one guest and one night.

In **Clustering → Supplementary evidence**, inspect the completed count/covariance searches, controlled A/B/C comparisons, feature-weight sensitivity, cancellation descriptions and preserved report/temporal figures. Both original approved clustering models and weights of 0.65 were retained. The original Comparison, K-Means & GMM and Hierarchical tabs remain available. The K-Means/GMM entries in **Tuning** also link to this evidence; the detailed dashboard opens separately without replacing the cluster explorer.

To review the current GUI without fitting anything, run `.\.venv\Scripts\python.exe main.py` from this repository. Startup loads existing artifacts. If the two previously approved supervised pipelines are absent from `artifacts/gui/`, their booking predictions remain unavailable until those artifacts are restored; evidence browsing and clustering model loading still work. Do not run the setup/training commands above as part of a GUI-only review.

The package versions are pinned in [requirements.txt](requirements.txt). The Windows application setup documents Python 3.13; the recorded final supervised evaluation used Python 3.14.0. Exact evaluation replay checks the recorded software versions, so an environment that runs the GUI is not automatically interchangeable with a historical evaluation environment. Each teammate creates their own environment and local artifacts.

## Dataset and preprocessing decisions

The authoritative variable definitions come from Nuno Antonio, Ana de Almeida and Luis Nunes, [Hotel booking demand datasets](https://pmc.ncbi.nlm.nih.gov/articles/PMC6297060/), *Data in Brief* 22 (2019), 41-49. The project CSV is [data/raw/H2.csv](data/raw/H2.csv); the course also provides this [H2 mirror](https://raw.githubusercontent.com/afaq-ahmad/Hotel-booking-demand-Case-Study/master/H2.csv). Source column names are preserved.

**ADR** means Average Daily Rate: lodging transaction value divided by staying nights. **IsCanceled** is 1 for a canceled booking and 0 otherwise. Each row represents a booking, not necessarily a unique customer.

The raw CSV is kept unchanged. Shared preparation produces 79,162 rows for the supervised workflow:

| Issue | Implemented decision and reason |
| --- | --- |
| Zero recorded guests | Remove 167 rows where all three guest counts are known and total zero; the actual party composition cannot be recovered reliably. |
| ADR = 5,400 | Remove one suspected extreme source outlier. This is a documented modeling decision, not proof of a source error; the next highest ADR is 510. Other ADR values are not automatically capped. |
| Zero ADR | Retain otherwise eligible rows. A zero price can be legitimate or unexplained; it is not automatically invalid. |
| Zero booked nights | Retain in the shared data and classification. Regression excludes these rows because a per-night target has an undefined denominator. |
| Missing Children | Retain the booking and preserve the unknown count until fitting. Use the shared training-median imputer inside each task pipeline. |
| Missing Country | Represent as `Unknown` in model preparation. Preserve literal `NA` as a valid country code. |
| Agent/Company NULL | Treat as `NotApplicable`, following the dataset meaning, rather than as an unknown numeric quantity. These identifiers are categorical. |
| Country aliases | Normalize `TMP` to `TLS` and `CN` to `CHN` in shared dataset preparation, using the supplied country reference. |
| Exact duplicate rows | Retain them: anonymized rows can describe separate bookings with identical recorded fields. Keep identical complete rows together in the outer split. |

Detailed flags and exclusion reasons are in [outputs/data_quality/](outputs/data_quality/). A review flag is not an automatic deletion rule.

### How the pipelines fit together

```text
Raw H2 -> fixed shared cleaning -> fixed train/test split
                                      |
                           task-specific input preparation
                                      |
                 training-fold imputation / encoding / scaling
                                      |
                        optional PCA or classification LDA
                                      |
                       model fitting and validation selection
                                      |
                   full-development fit -> frozen saved pipeline
                                      |
                    final test evaluation / booking inference
```

Shared preparation applies fixed rules; it does not learn a median or scaler from the complete dataset. During cross-validation, every learned transformation is fitted only on that fold's training rows. Validation rows reuse it unchanged. Final supervised pipelines learn preprocessing from development rows and reuse it on test bookings and application inputs.

All tasks reuse `TrainingMedianImputer` from `src/preprocessing/shared.py`. A median is the middle observed value; missing Children are estimated using the applicable fitting rows, rather than globally assumed to be zero. Regression retains an additional missingness indicator. Clustering fills Children **before** deriving TotalGuests, preserving known Adults and Babies.

Categorical predictors use one-hot encoding with unseen-category handling. Numeric scaling is used in regression and in the Logistic Regression/PCA/LDA classification pipelines. Classification trees keep the existing unscaled numeric representation. Clustering uses its own justified feature transformations and distances. Optional prepared task CSVs are inspection outputs; current supervised training reads the shared training split through the task preparation code.

## Features and leakage audit

Both supervised tasks use the same 23 source predictors, with different targets:

```text
LeadTime, ArrivalDateYear, ArrivalDateMonth, ArrivalDateWeekNumber,
ArrivalDateDayOfMonth, StaysInWeekendNights, StaysInWeekNights,
Adults, Children, Babies, Meal, Country, MarketSegment,
DistributionChannel, IsRepeatedGuest, PreviousCancellations,
PreviousBookingsNotCanceled, ReservedRoomType, Agent, Company,
CustomerType, RequiredCarParkingSpaces, TotalOfSpecialRequests
```

The assumed prediction point is an early booking snapshot. The retained fields describe arrival/stay plans, party composition, booking arrangements, requested services and previous booking history. This assumption is limited by the source data: recorded values can reflect later amendments, and H2 does not provide event-level histories proving that every retained value was available when the reservation was created.

Both targets are excluded from the predictor inputs. The remaining excluded fields are:

| Field | Reason for exclusion |
| --- | --- |
| ReservationStatus / ReservationStatusDate | Final outcome and its date can reveal the answer. |
| AssignedRoomType | Ultimate room assignment may occur after the assumed prediction point. |
| BookingChanges | Accumulates amendments through check-in or cancellation. |
| DaysInWaitingList | Completed waiting duration is not known at booking creation. |
| DepositType | Payment-derived information has timing and ADR-related proxy risks. |

Clustering has a separate allowlist. Its final optimized K-Means uses lead time, total nights, total guests, special requests and weekend share; optimized GMM uses lead time and total nights. The hierarchy uses the five-feature booking representation. ADR, IsCanceled and final reservation outcomes do not determine clustering features or parameter selection. The complete descriptive clustering cohort restores the ADR-5,400 record because price is outside its eligibility rules.

**Important limits:** the outer split groups complete rows, while supervised CV groups selected predictor patterns. Consequently, selected inputs can still match across the train/test boundary after excluded columns are removed. The split is preserved for comparability; the results do not establish performance for unseen customers or future time periods. Full-data EDA and the documented extreme-ADR exclusion also preceded splitting. Shared country aliases are applied during dataset preparation and in classification input cleanup; regression input cleanup does not independently apply these aliases, so use canonical country codes for inference. See the task notes and [workflow decisions](docs/workflow_decisions.md) for the detailed assumptions and remaining consistency work.

## Evaluation and current results

### Experimental protocol

- The fixed supervised split contains **63,329 development rows** and **15,833 test rows**, approximately 80/20, with seed 42 and cancellation-stratified complete-row groups.
- Classification uses all development/test rows. Regression uses **63,125 development** and **15,773 test** rows after excluding zero-night bookings.
- Model selection uses five-fold grouped CV on development data: stratified grouped folds for classification and grouped folds for regression. Matching selected inputs stay in one fold.
- All three supervised families per task have baseline and tuned results. Searches store their parameter spaces, best settings, timing and scores. Random Forest supplies the required ensemble model.
- Select regression by **lowest mean CV RMSE** and classification by **highest mean cancellation-class F1**. F1 balances precision and recall for class 1. Classification uses `estimator.predict()` with no test-driven threshold adjustment.
- CV summaries use fold means and population standard deviations (`ddof=0`). Pooled out-of-fold diagnostics are labeled separately. Tuning scores are selection results, not an independent performance estimate.
- Freeze configurations and the selected models before final test evaluation. Test results are completed and saved; they do not change the validation-selected winner. Do not retune using them.

### Regression

Lower MAE/RMSE is better; higher R2 is better. RMSE gives larger prediction errors more weight. Values below are rounded from the saved comparison/test CSVs.

| Configuration | Mean CV RMSE | Test RMSE | Test MAE | Test R2 |
| --- | ---: | ---: | ---: | ---: |
| Ridge baseline | 21.055 | 21.158 | 14.652 | 0.704 |
| Ridge tuned | 21.055 | 21.158 | 14.652 | 0.704 |
| Random Forest baseline | 16.030 | 15.546 | 8.219 | 0.840 |
| **Random Forest tuned (selected)** | **15.003** | **14.709** | **8.052** | **0.857** |
| Decision Tree baseline | 21.968 | 20.280 | 9.603 | 0.728 |
| Decision Tree tuned | 19.689 | 19.436 | 11.035 | 0.750 |
| Ridge + PCA | 21.324 | 21.401 | 14.866 | 0.697 |

Ridge tuning retained alpha 1, so its baseline and tuned results coincide. Tree tuning improved RMSE while increasing MAE, illustrating why the selection metric is stated in advance. [All regression test metrics](outputs/evaluation/supervised/regression/test_results.csv), including MSE, are retained alongside predictions, exclusions and figures.

### Classification

Higher F1, accuracy and ROC-AUC are better. ROC-AUC measures discrimination across decision thresholds. Precision, recall, Average Precision and confusion matrices are also saved.

| Configuration | Mean CV F1 | Test F1 | Test accuracy | Test ROC-AUC |
| --- | ---: | ---: | ---: | ---: |
| Random Forest baseline | 0.805 | 0.805 | 0.848 | 0.920 |
| **Random Forest tuned (selected)** | **0.819** | **0.817** | **0.851** | **0.934** |
| Logistic Regression baseline | 0.761 | 0.756 | 0.806 | 0.888 |
| Logistic Regression tuned | 0.774 | 0.760 | 0.795 | 0.886 |
| Decision Tree baseline | 0.769 | 0.777 | 0.818 | 0.816 |
| Decision Tree tuned | 0.796 | 0.794 | 0.821 | 0.903 |
| Logistic Regression + PCA | 0.773 | 0.759 | 0.794 | 0.886 |
| Logistic Regression + LDA | 0.770 | 0.757 | 0.788 | 0.881 |

[All classification test metrics and confusion counts](outputs/evaluation/supervised/classification/test_results.csv) are available. A prediction probability is an estimate for one booking, not the model's accuracy.

### PCA and LDA

PCA combines encoded inputs into fewer numerical components while preserving variation. Ridge retains 200 components, about 99.8% of fitting variance; Logistic Regression retains 200 components from 605 encoded features, about 99.79%. The original/PCA comparisons above did not favor PCA for the selected predictive metric. LDA uses cancellation labels to find a separating projection and retains one component for the binary task. Both reductions are fitted within the training pipeline, including during CV. Explained-variance tables and plots are stored with the respective experiments. Two-dimensional cluster projections are visual aids and are distinct from these supervised reduction experiments.

### Clustering

The complete descriptive analysis covers **79,163 eligible bookings**: raw H2 minus the 167 zero-guest records. Development preprocessing is learned on 44,329 fitting bookings, and selection uses 9,499 validation bookings. Final cluster estimators describe the full eligible cohort after selection; these full-cohort scores are **in-sample descriptive results**, not independent test performance.

| Algorithm | Baseline | Optimized configuration | Interpretation |
| --- | --- | --- | --- |
| K-Means | Four clusters in the earlier mixed representation | Four clusters using five numerical booking features | Longer stays with requests, larger parties, short-notice stays, and advance bookings with few requests. |
| GMM | Four diagonal components on numerical features | Two diagonal components using transformed lead time and nights | Advance-arrival and near-arrival patterns, with soft membership probabilities. |
| Hierarchical | Ward linkage, four groups | Average linkage, two groups | A smaller larger-party segment and a broad main group. |

The hierarchy fits a reproducible **5,000-booking sample**; other records receive nearest-centroid assignments. It is not presented as a full 79,163-row agglomerative fit. Comparisons use matched evaluation rows and shared behavioral/mixed representations, with Silhouette (higher is better), Davies-Bouldin (lower is better), cluster sizes, stability, runtime and interpretability. Outcomes are not used to tune clusters. Parameter ledgers, original-unit profiles, PCA views and dendrograms are included in the [combined clustering comparison](docs/clustering/member5_comparison.md) and [comparison CSV](outputs/clustering/member5/comparison.csv). See also the [clustering methodology](docs/clustering/report.md) and [offline explorer](outputs/clustering/completion/index.html).

## Repository structure

```text
ML_Project/
  README.md, requirements.txt       Setup, methodology and pinned dependencies
  main.py                          FastAPI backend and local application startup
  prepare_gui.py                   Fit/save the selected supervised demo pipelines
  City Hotel - *.cmd               Windows setup/browser/desktop launchers
  data/
    raw/                           Original H2.csv
    reference/                     Country-code reference and notes
    preprocessed/                  Shared cleaned data and fixed train/test CSVs
  src/
    data/                          Exploration, quality checks and EDA
    preprocessing/                 Shared rules plus task-specific pipeline builders
    regression/                    Regression experiments and comparisons
    classification/                Classification experiments, reductions and audits
    clustering/                    Searches, full-cohort analysis and assignment tools
    evaluation/                    Supervised freezing and final test evaluation
  gui/                             Web interface and generated report snapshots
  desktop/                         Dedicated Windows application launcher
  tools/                           Optional environment/application setup helpers
  artifacts/                       Local fitted pipelines and available metadata
  outputs/
    data_quality/, tables/, figures/ Shared analysis and audits
    regression/, classification/   Experiment-specific results and search records
    supervised_comparison/         Unified development-validation comparisons
    evaluation/supervised/         Freeze manifests and final supervised test results
    clustering/                    Clustering comparisons, profiles and explorer
  docs/                            Methodology, experiment notes and reports
  tests/                           Input, pipeline, evaluation and integration checks
```

Historical folder/file names are retained for compatibility. They do not indicate that the current project is divided by development stage or contributor.

## Reproduction commands

Run from the repository root. Normal application use needs only the setup/launch steps above. The following commands regenerate analysis or experiments; they can overwrite generated outputs and are not required each time the GUI opens.

### Inspect and prepare data

```powershell
python src/data/explore_data.py
python src/data/check_data_quality.py
python src/data/adr_crosschecks.py
python src/data/statistics_plots.py
python src/preprocessing/preprocessing_pipeline.py
python src/preprocessing/split_data.py
python src/preprocessing/audit_split.py
```

The cleaned CSVs and fixed split are already included. Do not edit them manually or regenerate a different split while comparing existing results. Prepared task CSVs can optionally be generated with `python -m src.preprocessing.regression.prepare_regression_data` and `python -m src.preprocessing.classification.prepare_classification_data`.

### Train and tune supervised experiments

```powershell
python -m src.regression.ridge_random_forest
python -m src.regression.train_decision_tree --jobs 2
python -m src.classification.tune_random_forest --jobs 2
python -m src.classification.train_logistic_regression
python -m src.classification.compare_pca_lda
python -m src.classification.train_decision_tree --jobs 2
```

These development experiments fit models and may take substantial time. They do not perform final test evaluation. Search spaces and best parameters are recorded in the experiment outputs and linked task notes.

### Generate comparison figures and refresh the interface

```powershell
python -m src.regression.compare_all_regression
python -m src.classification.compare_all_classification
python gui/build.py
```

The first two commands summarize saved CV results into `outputs/supervised_comparison/`; they do not retrain models. The builder refreshes the GUI's report snapshot. If validation rankings change in a new experiment, review selection and regenerate the demo artifacts with `python prepare_gui.py` before restarting.

### Frozen supervised evaluation

The existing test tables are published results. [Freeze/evaluation commands](docs/frozen_supervised_commands.md) document the full protocol. For a new experimental run, the sequence is:

```powershell
python -m src.evaluation.freeze_models --jobs 2
python -m src.evaluation.evaluate_all_classification
python -m src.evaluation.evaluate_all_regression
```

Freezing registers eight classification and seven regression configurations, reuses verified artifacts or fits missing fixed configurations on development data, and writes both manifests. Review the manifests before running the evaluation commands. Evaluation loads saved pipelines without training.

**The final checkout already contains evaluation outputs.** Its guards deliberately block creating/replacing a freeze after final evaluation has started; the sequence above is not the normal artifact-setup route for this checkout. Use `prepare_gui.py` and clustering `restore` for a teammate's local demo. Do not remove the published evaluation records merely to bypass the guards. Replaying the historical frozen evaluation requires the exact recorded environment, artifacts, sources and manifests; `--repeat` permits only an unchanged evaluation. A new development experiment should use a separate working copy and an explicitly revised result protocol.

### Clustering and checks

```powershell
python -m src.clustering.completion restore
python -m src.clustering.completion assign --algorithm gmm --input outputs/clustering/completion/demo_bookings.csv
python -m src.clustering.completion_dashboard
python -m unittest discover -s tests -v
```

For deliberate experiment reproduction, `python -m src.clustering.completion_study screen` reruns the K-Means/GMM development search, and `python -m src.clustering.member5_compare` reruns the hierarchical search and combined comparison. Follow the [clustering methodology](docs/clustering/report.md) for stability, freeze and full-cohort stages; restoration is the intended route for ordinary local inference. Some checks require regenerated local artifacts. These commands are provided for reproduction; this README edit does not imply a fresh test run.

## Documentation and deliverables

| Topic | Where to find it |
| --- | --- |
| Regression preparation and assumptions | [Input contract and leakage decisions](docs/regression_milestone1.md) |
| Ridge, Random Forest and PCA | [Experiments and tuning](docs/regression_milestone2.md) |
| Decision Trees | [Regression](docs/decision_tree_regression.md), [classification](docs/decision_tree_classification.md) |
| Classification methodology and results | [Experiments](docs/classification_milestone2.md), [results](docs/classification_milestone2_results.md), [pipeline integration](docs/classification_preprocessing_integration.md) |
| Validation comparison reproduction | [Comparison commands](docs/supervised_comparison_commands.md) |
| Artifact provenance and final evaluation | [Freeze/evaluation guide](docs/frozen_supervised_commands.md), [saved manifests and test outputs](outputs/evaluation/supervised/) |
| Clustering methods and interpretation | [Methodology](docs/clustering/report.md), [three-algorithm comparison](docs/clustering/member5_comparison.md) |
| Application walkthrough | [Demo guide](docs/gui_discussion_guide.md) |
| Supporting report files | [Classification report](docs/member2_final_report.md), [application and combined-results report](docs/Member_5_Report.pdf) |
| Shared decisions and follow-up items | [Workflow decisions](docs/workflow_decisions.md) |

Some supporting notes preserve earlier progress statements. The completed test CSVs and their evaluation metadata are the source for the final supervised numbers shown here. The README is an entry point; the required project report must also cover the complete leakage audit, experiments, tuning, clustering interpretation and model selection.

For the submitted ZIP, include source, configurations, this README, requirements, reports, result tables/figures and useful metadata. **Exclude trained model and fitted preprocessing/pipeline files** (`.joblib`, `.pkl`, `.pickle`), local environments, caches and `.git/`. These fitted files must still be generated and available locally for the live discussion. JSON metadata/receipts are not trained pipelines and can be submitted; the current ignore rules also omit the entire local `artifacts/clustering/` directory. `.gitignore` does not filter a manually created ZIP, so check its contents separately. Prefer a Git checkout that preserves the `.gitattributes` line endings used by fingerprint checks.

## Team and contributions

**Team 63.** Contributions are summarized by implemented area; the GitHub history records the individual changes. Each person uses their own account and should be able to explain the complete system.

| Name | Student ID | GitHub | Main implemented contributions |
| --- | --- | --- | --- |
| Ainour Hesham Abdelkader Elshamy | 23P0111 | [ainourelshamy37-del](https://github.com/ainourelshamy37-del) | Initial regression reference; K-Means/GMM development, clustering pipelines, full-cohort analysis and integration. |
| Mariam Mohamed Hashem Mahmoud Ahmed Abdelrahman | 23P0195 | [mariam-mhmaa](https://github.com/mariam-mhmaa) | Shared data preparation, Decision Tree regression/classification, unified supervised comparisons, freezing and final evaluation. |
| Nour Alaaeldin Elsayed Aly Radwan | 23P0229 | [RadwanNour](https://github.com/RadwanNour) | Hierarchical clustering, common clustering comparisons, GUI/desktop integration and optional application setup. |
| Roaa Waleed Ahmed Elsayed | 2300124 | [roaawaleedahmed5-pixel](https://github.com/roaawaleedahmed5-pixel) | Classification preparation, Random Forest/Logistic Regression tuning, PCA/LDA and classification pipeline verification. |
| Kareem Nasrat Abdelsattar Nazlawi | 1990002 | [Vergy-7](https://github.com/Vergy-7) | Ridge and Random Forest regression, hyperparameter tuning and regression PCA comparisons. |
