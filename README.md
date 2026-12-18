# City Hotel Booking ML Project

## City Hotel application

**First time on Windows?** Install 64-bit Python 3.13 with its launcher, then double-click **City Hotel - Setup (optional).cmd** in a trusted, complete Git checkout. Use a short local path such as `C:\ML_Project`. Internet is needed to install dependencies. Keep the console open while the models are prepared. This can take several minutes. A successful setup verifies a sample prediction and opens the browser.

Setup follows the existing launcher order, using the project runtime or `.venv` if present and creating `.venv` otherwise. It installs missing or mismatched requirements there, prepares missing supervised models, and restores missing or outdated clustering models. Never copy another computer's virtual environment or load untrusted model files. Use Git to clone the repository so the clustering input checksums match.

**Already configured?** Skip setup and double-click either original launcher in the project root.

| Launcher | What opens |
| --- | --- |
| **City Hotel - Desktop.cmd** | A dedicated Microsoft Edge app window. Closing the window stops its private server when its Edge process exits. |
| **City Hotel - Browser.cmd** | The same application in the default browser. Keep the console open during the demo. |

Both launchers use the same local project, saved models and preprocessing. Desktop mode requires Edge and Python. Keep the launchers beside `Launch Hotel.cmd`, which selects the project Python environment. The local shortcut is optional. The checkout includes the final supervised evaluation tables in Models. The [Member 5 report](docs/Member_5_Report.pdf) summarizes the final scores, clustering comparison and demo.

For the TA demonstration, open **Test a booking**, choose **Load example** or enter a reservation manually, then choose **Predict booking**. No CSV is required.

For a fresh checkout, use Python 3.13 in a virtual environment with the project data and experiment outputs available. Run from the project root.

```sh
python -m pip install -r requirements.txt
python prepare_gui.py
python -m src.clustering.completion restore
python main.py
```

The restore command recreates the approved K-Means and GMM artifacts for live booking segments. See the [three-algorithm comparison](docs/clustering/member5_comparison.md). Supervised preparation fits both prediction pipelines once and verifies that they reload. The files under `artifacts/gui` are local and excluded from Git. Only use trusted, locally generated joblib files. Later launches only need `python main.py`. Opening the HTML file directly only provides the reports.

After updating experiment outputs, run `python gui/build.py` to refresh the report snapshot. Check the selected configurations and rerun preparation if the rankings change. See the [demo guide](docs/gui_discussion_guide.md) for evaluation limits and a walkthrough.

- **GitHub repository:** https://github.com/mariam-mhmaa/ML_Project
- **Last commit before this README update (Submitted commit SHA):** `7f59ef1057e15f7c2f9349e57363f724dbcd5fe6`

This project uses the City Hotel booking dataset (`data/raw/H2.csv`) for the CSE382 Introduction to Machine Learning project. The dataset has 79,330 bookings and 31 columns.

## Team

| Team | ID | Name | Grp | Sec | Major | GitHub |
| --- | --- | --- | --- | --- | --- | --- |
| 63 | 23P0111 | Ainour hesham abdelkader elshamy | 1 | 2 | MCTA | [ainourelshamy37-del](https://github.com/ainourelshamy37-del) |
| 63 | 23P0195 | Mariam Mohamed Hashem Mahmoud Ahmed Abdelrahman | 1 | 1 | MCTA | [mariam-mhmaa](https://github.com/mariam-mhmaa) |
| 63 | 23P0229 | Nour Alaaeldin Elsayed Aly Radwan | 1 | 1 | MCTA | [RadwanNour](https://github.com/RadwanNour) |
| 63 | 2300124 | Roaa waleed ahmed elsayed | 1 | 1 | MCTA | [roaawaleedahmed5-pixel](https://github.com/roaawaleedahmed5-pixel) |
| 63 | 1990002 | Kareem Nasrat Abdelsattar Nazlawi | 3 | 5 | CAIE | [Vergy-7](https://github.com/Vergy-7) |

## Setup

Use **64-bit Python 3.13** (tested with 3.13.13). Install Python separately;
`requirements.txt` installs the project's Python packages. Each teammate creates
their own environment; no downloaded Python installation or environment is shared
through Git.

On Windows, from PowerShell:

```powershell
git clone https://github.com/mariam-mhmaa/ML_Project.git
cd ML_Project
py -3.13 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe -m pip check
```

If the repository is already cloned, skip the first two commands and open its root
(the folder containing this README, `src/`, and `data/`). If the Python launcher
is unavailable, use `python -m venv .venv` with Python 3.13 on PATH.
If `.venv` already exists, use its interpreter directly and skip environment
creation; the install and dependency-check commands still apply.

On macOS/Linux, the equivalent setup is:

```bash
python3.13 -m venv .venv
.venv/bin/python -m pip install -r requirements.txt
.venv/bin/python -m pip check
```

The Windows setup is verified; macOS/Linux commands follow the same environment
layout but have not been tested here. In VS Code, use **Python: Select Interpreter**
and choose `.venv/Scripts/python.exe` on Windows or `.venv/bin/python` on macOS/Linux.

Run all project commands from the repository root. In the commands below,
`python` means the environment's Python: use `.\.venv\Scripts\python.exe` on
Windows or `.venv/bin/python` on macOS/Linux if you have not activated it.

The requirements cover the current shared scripts, classification preparation,
regression, and tests. They include NumPy, pandas, Matplotlib, scikit-learn, and
joblib; pip installs their dependencies automatically. No notebook, CUDA, Codex,
or uv installation is required to run this repository.

The tracked CSVs and country reference are included, so a fresh clone already has
the inputs. Regression can start directly from `data/preprocessed/train.csv`;
rerunning the shared cleaning/split scripts is optional and is not part of a normal
regression run.

## Work completed so far

The scripts below follow the order of our data analysis and preparation. Run them from the project folder.

Current refactors and the proposed common preprocessing/evaluation protocol are
tracked in [workflow decisions](docs/workflow_decisions.md). Classification now
builds its current training view directly from the shared training split; its
prepared CSV is optional for inspection. Child-count estimation now shares one
training-median implementation across all three tasks. Regression/classification
inputs were verified unchanged in all five validation folds, so their existing
scores remain applicable. Clustering was rerun after correcting guest totals;
previous clustering outputs were archived. See
`outputs/preprocessing/child_imputation_impact.json` for the compatibility checks.

1. **Inspect the raw data.** `src/data/explore_data.py` shows the dataset size, column names, data types, missing values, duplicate rows, and examples of the original text values. It does not change the data.

   ```powershell
   python src/data/explore_data.py
   ```

2. **Check data quality.** `src/data/check_data_quality.py` checks the expected columns, missing markers, number and date rules, country codes, and unusual values such as zero guests or very high room rates. It flags records for review without changing `H2.csv`. Reports are saved in `outputs/data_quality/`.

   ```powershell
   python src/data/check_data_quality.py
   ```

3. **Cross-check ADR.** `src/data/adr_crosschecks.py` compares zero ADR with total nights, total guests, market segment, and reservation status. It writes `outputs/data_quality/adr_zero_crosscheck.csv` and `adr_zero_case_profiles.csv`. It does not change `H2.csv`.

   ```powershell
   python src/data/adr_crosschecks.py
   ```

   The current H2 report finds 1,208 zero-ADR rows: 331 also have zero nights, 137 also have zero guests, and 67 have both. These counts overlap. The article defines ADR per staying night, so zero nights accounts for why these 331 rows cannot have a normal per-night rate. Of all 542 `Complementary` bookings, 508 have zero ADR; the category suggests a zero-price booking but the article does not confirm each case. Another 327 zero-ADR rows have positive nights and guests in other market segments.

4. **Summarize and plot the data.** `src/data/statistics_plots.py` makes summary tables and charts for numeric and categorical values, skewness, and outliers. For this analysis, it removes surrounding spaces from text and, in memory, treats `NULL` in `Country` as missing. `NULL` in `Agent` and `Company` means "not applicable", so the tables report it separately from missing values. Tables are saved in `outputs/tables/` and figures in `outputs/figures/`. This analysis uses the full raw dataset, including duplicate rows.

   ```powershell
   python src/data/statistics_plots.py
   ```

5. **Preprocess the full dataset.** `src/preprocessing/preprocessing_pipeline.py` removes the 167 bookings with zero recorded guests and the one booking with ADR 5,400. It standardizes `Country` by changing three `TMP` values to `TLS` and 569 `CN` values to `CHN`. It saves all 79,162 remaining bookings in `data/preprocessed/H2_preprocessed.csv`. The raw file is unchanged, and `outputs/data_quality/preprocessing_exclusions.csv` lists the removed raw row numbers and reasons.

   ```powershell
   python src/preprocessing/preprocessing_pipeline.py
   ```

6. **Split the preprocessed data.** `src/preprocessing/split_data.py` assigns each exact-duplicate group wholly to train or test, using one of five stratified group folds and a fixed random seed. It saves 63,329 rows in `data/preprocessed/train.csv` and 15,833 in `data/preprocessed/test.csv` (about 80% / 20%).

   ```powershell
   python src/preprocessing/split_data.py
   ```

7. **Audit the split.** `src/preprocessing/audit_split.py` checks that all preprocessed rows appear in exactly one split and that no exact row appears in both. It compares numeric values and category percentages. Reports are in `outputs/tables/13_split_integrity.csv`, `14_split_numeric_comparison.csv`, and `15_split_category_comparison.csv`.

   ```powershell
   python src/preprocessing/audit_split.py
   ```

8. **Prepare classification training data for inspection (Milestone 1 preparation).** `src/preprocessing/classification/prepare_classification_data.py` builds a cleaned training dataset for cancellation classification from `data/preprocessed/train.csv`, with booking-time-oriented feature exclusions and shared missing-value rules. `src/classification/audit_training_data.py` writes focused audit tables to `outputs/classification/`.

   ```powershell
   python src/preprocessing/classification/prepare_classification_data.py
   python src/classification/audit_training_data.py
   ```

   Details and assumptions are documented in `docs/classification_milestone1.md`.

9. **Run the untuned classification baseline (Milestone 1).** `src/classification/run_milestone1_baseline.py` runs grouped stratified 5-fold cross-validation on the current task view of shared `train.csv` using a fold-local preprocessing + `RandomForestClassifier(random_state=42, n_jobs=-1)` pipeline and a `DummyClassifier(strategy="prior")` reference. It saves fold assignments, out-of-fold predictions, metrics, plots, reproducibility metadata, and a full-training fitted pipeline artifact.

   ```powershell
   python src/classification/run_milestone1_baseline.py
   ```

   Results, interpretation, limitations, and remaining Milestone 2 work are documented in `docs/classification_milestone1.md`.

10. **Prepare, audit, and run the regression Milestone 1 baseline.** Regression
   starts from shared `train.csv`, excludes zero-night bookings only in its own
   view, and retains positive-night zero-rate bookings. The untuned Linear
   Regression and mean-dummy comparison uses grouped five-fold cross-validation
   with imputation, encoding, and scaling fitted separately inside each fold.

   ```powershell
   python src/preprocessing/regression/prepare_regression_data.py
   python src/regression/audit_training_data.py
   python src/regression/train_baseline.py --save-artifact
   python -m unittest discover -s tests -v
   ```

   On 63,125 eligible training rows, pooled out-of-fold MAE / RMSE / R2 are
   **14.563 / 21.105 / 0.702** for Linear Regression versus
   **29.260 / 38.657 / approximately 0** for the dummy. These are preliminary
   validation results, not final test results. Tables and figures are in
   `outputs/regression/`; the optional local fitted pipeline is in
   `artifacts/regression/`. The regression scripts never open `test.csv`.

   See [the regression note](docs/regression_milestone1.md) for the feature list,
   prediction-time assumptions, quality decisions, leakage audit, results, and
   remaining plan.

11. **Run the clustering Milestone 1 baseline.** The training-only K-Means
   workflow derives eight booking-behaviour features, performs median imputation,
   skew reduction, and scaling in one reproducible pipeline, and writes the
   Silhouette Score, Davies-Bouldin Index, assignments, sizes, profiles, leakage
   audit, heatmap, and metadata to `outputs/clustering/`.

   ```powershell
   python src/clustering/run_milestone1_baseline.py
   python -m unittest discover -s tests -v
   ```

   The baseline uses all 63,329 training rows and never opens `test.csv`. Its
   Silhouette Score is **0.2122** on a fixed 10,000-row sample and its
   Davies-Bouldin Index is **1.3107**. See
   [Member 5 clustering explanation](docs/clustering_milestone1_explanation.md)
   for feature justification, parameter choices, full leakage audit, cluster
   profiles, limitations, and the Milestone 2 experiment plan.

12. **Run Ridge and Random Forest regression with tuning and PCA (Milestone 2).**
   `src/regression/ridge_random_forest.py` runs baseline and tuned Ridge, Ridge
   on PCA features, and baseline and tuned Random Forest. It uses the same rows,
   pipeline and grouped five folds as the regression Milestone 1 baseline, and
   `GridSearchCV` picks the settings with the lowest mean CV RMSE.

   ```powershell
   python src/regression/ridge_random_forest.py
   ```

   Mean CV RMSE / R2 are **21.05 / 0.703** for Ridge (tuning kept the default
   alpha 1), **21.32 / 0.696** for Ridge + PCA (200 components, 99.8% of the
   variance), and **15.00 / 0.849** for the tuned Random Forest (16.03 / 0.828
   untuned). The run takes about 40 minutes. Tables and figures are in
   `outputs/regression/ridge_rf/`, and the three tuned pipelines are saved
   locally in `artifacts/regression/`. The script never opens `test.csv`. See
   [the Milestone 2 regression note](docs/regression_milestone2.md) for search
   spaces, results, the PCA comparison and interpretation.

## Complete City Hotel clustering

Open the [offline cluster explorer](outputs/clustering/completion/index.html) for
named segments, original-unit booking profiles, baseline comparisons and the
full eligible H2 segmentation. The [completion report](docs/clustering/report.md)
documents development and results. The [earlier review benchmark](https://github.com/mariam-mhmaa/ML_Project/blob/64613329d2471e3e773d586559bde2753675dea7/docs/clustering/final_report.md)
preserves its original independent test results.

```powershell
python -m src.clustering.completion restore
python -m src.clustering.completion assign --algorithm gmm --input outputs/clustering/completion/demo_bookings.csv
python -m src.clustering.completion_dashboard
```

The restoration command regenerates the fitted artifacts and checks all saved
assignments. The assignment command loads those artifacts. Package the course
ZIP from a Git checkout so `.gitattributes` preserves frozen byte fingerprints.
Keep serialized pipelines local for the discussion.

## Task folder convention

| Content | Location |
| --- | --- |
| Shared cleaning and split | `src/preprocessing/`, `data/preprocessed/` |
| Regression-specific preparation | `src/preprocessing/regression/` |
| Optional reproducible regression data | `data/preprocessed/regression/` |
| Regression audits and experiments | `src/regression/` |
| Regression tables and figures | `outputs/regression/` |
| Fitted regression pipelines | `artifacts/regression/` |
| Clustering baseline and audits | `src/clustering/`, `src/preprocessing/clustering/` |
| Clustering tables and figures | `outputs/clustering/` |
| Derived features reused across tasks, if needed | `src/features/` |

Classification and clustering follow the same task-folder pattern. Do not edit
shared CSVs by hand or refit learned preprocessing on test data.

## Documentation

- **This README** is the team entry point: setup, shared workflow, task commands,
  folder conventions, and current status.
- [Regression Milestone 1](docs/regression_milestone1.md) contains the regression
  feature decisions, leakage audit, experiment protocol, results, and remaining plan.
- [Regression Milestone 2](docs/regression_milestone2.md) covers the Ridge and
  Random Forest experiments, their tuning, the PCA comparison and the saved pipelines.
- [Classification Milestone 1](docs/classification_milestone1.md) documents that
  task's current preparation and assumptions.
- [Member 5 Clustering Milestone 1](docs/clustering_milestone1_explanation.md)
  documents the segmentation purpose, selected attributes, leakage audit,
  baseline results, profiles, and later experiment plan.
- [Milestone 1 submission checklist](docs/milestone1_submission_checklist.md)
  gives the report assembly order, fresh-setup commands, and ZIP exclusions.
- [Regression artifacts](artifacts/regression/README.md) explains the generated
  pipeline and how to recreate it locally.

Local `.venv/`, `.python-runtime/`, and `.codex-task-cache/` folders are development
tools, not project deliverables. They are ignored by Git and are not required in a
fresh clone. Do not force-add them. Keep source, requirements, task notes, result
tables, figures, and metadata in the repository. Also exclude local environments,
caches, `.git/`, and fitted pipelines when creating a submission ZIP manually.

## Preprocessing decisions

Here, **remove** means leave a row out of the preprocessed dataset. **Flag** means keep it for review without changing its value. `outputs/data_quality/flagged_values.csv` lists the original raw row numbers with quality flags. Its counts include rows later removed by the pipeline.

| Decision | Condition | Original rows | Rows after preprocessing | Reason |
| --- | --- | ---: | ---: | --- |
| Remove | Total guests = 0 | 167 | 0 | The actual guest count cannot be inferred; 144 are marked `Check-Out`. |
| Remove | ADR = 5,400 | 1 | 0 | Suspected source outlier; the next highest ADR is 510. |
| Flag | Total nights = 0 | 331 | 264 | All have ADR = 0; 308 are marked `Check-Out` on their arrival date. Same-day use is possible but unconfirmed. |
| Flag | ADR = 0, positive nights and guests, `Complementary` | 480 | 480 | A free booking is plausible, but not confirmed for each row. |
| Flag | ADR = 0, positive nights and guests, other segment | 327 | 327 | The zero rate remains unexplained. |
| Flag | Missing `Children` | 4 | 4 | The guest count is incomplete, not proven to be zero. |
| Flag | Missing `Country` | 24 | 16 | Eight also had zero guests and were removed; handle the remaining missing values later. |
| Map | Historical country code `TMP` | 3 | 0 | Replace with `TLS` for Timor-Leste; all three rows stay. |
| Map | Two-letter country code `CN` | 569 | 0 | Replace with `CHN` so all 1,434 China bookings share one code. |

The two removal rules exclude **168 distinct bookings**. The 67 bookings with both zero guests and zero nights are removed under the zero-guest rule. The remaining zero-ADR bookings are 264 zero-night rows, 480 `Complementary` rows, and 327 rows in other market segments. Exact duplicate rows are kept and grouped together when splitting.

## Split assumptions and limitations

The [dataset article](https://repositorio.iscte-iul.pt/bitstream/10071/16929/1/Hotelbookingdemanddatasets.pdf) says each row represents a booking and that identifying information was removed. It does not say identical rows are errors. We therefore keep them because separate bookings may have the same recorded values. Keeping each exact-duplicate group on one side of the split prevents an identical full row from appearing in both training and test files. The `TMP` to `TLS` mapping follows the [ISO country-code change notice](https://www.iso.org/files/live/sites/isoorg/files/archive/pdf/en/newsletter_v-5_east_timor.pdf). The [UN country-code table](https://unstats.un.org/unsd/methodology/m49/overview/) lists `CN` and `CHN` as the two-letter and three-letter codes for China.

The split audit confirms that all **79,162 preprocessed rows** are retained, no exact row crosses the split, and both sets have a 41.8% cancellation rate. ADR medians are 99.25 (train) and 100 (test); both 95th percentiles are 175.5. The largest main market-segment difference is 1.6 percentage points for `Offline TA/TO`. We keep this fixed split for modeling.

Grouping by exact full rows prevents exact matches across the split; it does not establish whether two matching rows are actually the same booking.

The shared pipeline only applies the agreed removal and country-code rules. Each
task handles its own remaining missing values, quality decisions, encoding, and
scaling. Regression now implements these steps and an untuned baseline with grouped
five-fold cross-validation on `train.csv`. Its booking-creation scenario relies on
unverified snapshot assumptions documented in the regression note. The existing
outer split groups complete rows, so selected model inputs may still match across
the holdout boundary after columns are removed. `test.csv` remains reserved for
final model evaluation; the earlier shared split audit inspected its integrity and
distributions but did not train or select a regression model.

## Milestone 1 submission handoff

The specification requires initial regression, classification, and clustering
experiments now.

Completed classification work:

- classification preparation and audit on training data;
- untuned `RandomForestClassifier(random_state=42, n_jobs=-1)` baseline plus
  `DummyClassifier(strategy="prior")` reference;
- grouped stratified five-fold cross-validation with fold-local preprocessing;
- saved training/validation metrics, out-of-fold predictions, plots, and
  experiment metadata under `outputs/classification/`;
- code path to fit, save, and reload-verify a local full-training pipeline
  artifact.

Remaining team work:

- combined team progress report with member names, GitHub accounts, and
  contribution summary;
- Milestone 2 final test-set evaluation using frozen workflows (no test-driven
  tuning).

After committing the final submission version, record its actual SHA in the
submission copy of the README (obtain it with `git rev-parse HEAD`). Exclude local
Python/environment/cache folders and serialized fitted pipelines from the submission ZIP. Include source,
regeneration commands, task notes, result tables, figures, and metadata. Fitted
artifacts remain available locally for later development and the final discussion.

## Milestone 2 — Member 2 classification

Six classification configurations are trained, validated and refitted: RF baseline/tuned, LR baseline/tuned, LR + PCA and LR + LDA. The final five-fold validation F1 is **0.818559** for tuned RF, the best Member 2 candidate. All 26 unit tests passed; all six fitted pipelines passed reload checks. The reserved test remains unevaluated pending coordinated team selection.

- [Methodology and reproduction](docs/classification_milestone2.md)
- [Results, comparison diagrams and findings](docs/classification_milestone2_results.md)
- [Discussion guide](docs/classification_discussion_guide.md)
- [Verified final fold scores, timing and reload status](outputs/classification/milestone2/comparison/verified_refit_metrics.csv)
- [Refit manifest and technical audit](docs/classification_preprocessing_integration.md)

Local artifacts are excluded from Git. If regeneration is necessary, run `python -m src.classification.refit_frozen --jobs 4` in the pinned environment. This replays the six fixed configurations and recreates the full-development pipelines without repeating the hyperparameter search or reading the reserved test set.
