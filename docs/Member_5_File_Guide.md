# Member 5 file guide

Start with sections 1, 2 and 4 for the implementation. Each heading gives the folder. The links open individual files. Generated results document what a run produced. Team dependencies are listed separately because using a model in the GUI does not imply authorship of the model.

## 1. Milestone 1 · Initial K-Means

### From the project root

| File | Purpose |
|---|---|
| [`src/preprocessing/clustering/preprocessing.py`](../src/preprocessing/clustering/preprocessing.py) | Builds booking features and handles missing child counts using training data. Defines which inputs are allowed. |
| [`src/clustering/run_milestone1_baseline.py`](../src/clustering/run_milestone1_baseline.py) | Fits four K-Means clusters on 63,329 training bookings, scores them and writes the files below. |
| [`tests/test_clustering.py`](../tests/test_clustering.py) | Checks feature construction, missing and invalid values, and baseline clustering behaviour. |
| [`docs/clustering_milestone1_explanation.md`](../docs/clustering_milestone1_explanation.md) | Explains this early experiment. Its scores belong to a different population and feature setup from the final comparison. |

### `outputs/clustering`

| File | Purpose |
|---|---|
| [`baseline_metrics.csv`](../outputs/clustering/baseline_metrics.csv) | Initial silhouette, Davies–Bouldin, inertia, fitting time and sample sizes. |
| [`cluster_assignments.csv`](../outputs/clustering/cluster_assignments.csv) | Group assigned to each training booking. |
| [`cluster_sizes.csv`](../outputs/clustering/cluster_sizes.csv) | Number of bookings in each group. |
| [`cluster_profiles.csv`](../outputs/clustering/cluster_profiles.csv) | Summarizes the booking characteristics of each group. |
| [`cluster_profile_heatmap.png`](../outputs/clustering/cluster_profile_heatmap.png) | Makes differences in those profiles visible using colour. |
| [`experiment_metadata.json`](../outputs/clustering/experiment_metadata.json) | Records how the baseline experiment was configured. |
| [`leakage_audit.csv`](../outputs/clustering/leakage_audit.csv) | Explains which source columns were used or excluded and why. |
| [`children_imputation_audit.csv`](../outputs/clustering/children_imputation_audit.csv) | Records the affected bookings, estimated child counts and resulting party sizes. |

## 2. Milestone 2 · Hierarchical clustering and three-method comparison

### From the project root

| File | Purpose |
|---|---|
| [`src/clustering/member5_compare.py`](../src/clustering/member5_compare.py) | Builds trees from a sample of 5,000 fitting bookings, evaluates 30 configurations, selects a cut, assigns other bookings and combines the results with Member 4’s K-Means and GMM scores. |
| [`tests/test_member5_comparison.py`](../tests/test_member5_comparison.py) | Checks shared evaluation samples and booking assignments. |

### `outputs/clustering/member5`

| File | Purpose |
|---|---|
| [`search.csv`](../outputs/clustering/member5/search.csv) | All 30 trials, including eligibility and scores. Use this to explain why average linkage with Euclidean distance and two groups was selected. |
| [`panels.json`](../outputs/clustering/member5/panels.json) | Identifies the common scoring samples so methods can be compared on the same bookings. |
| [`comparison.csv`](../outputs/clustering/member5/comparison.csv) | Main results table. Compare baseline with optimized for each method, then compare methods within the same population and feature view. Use behavioural or mixed views for cross-method rankings. |
| [`profiles.csv`](../outputs/clustering/member5/profiles.csv) | Describes the hierarchy groups in original booking units so you can explain what separates them. |
| [`baseline_reused_validation.csv`](../outputs/clustering/member5/baseline_reused_validation.csv) | Four-group Ward assignments for 9,499 validation bookings. |
| [`optimized_reused_validation.csv`](../outputs/clustering/member5/optimized_reused_validation.csv) | Two-group average-linkage assignments for the same validation bookings. |
| [`baseline_complete_descriptive_in_sample.csv`](../outputs/clustering/member5/baseline_complete_descriptive_in_sample.csv) | Baseline assignments for all 79,163 eligible bookings. |
| [`optimized_complete_descriptive_in_sample.csv`](../outputs/clustering/member5/optimized_complete_descriptive_in_sample.csv) | Selected assignments for all eligible bookings. Used to compare individual bookings with Member 4’s assignments. This cohort includes development records. |
| [`baseline_tree.png`](../outputs/clustering/member5/baseline_tree.png) | Dendrogram showing how Ward linkage merged groups. |
| [`optimized_tree.png`](../outputs/clustering/member5/optimized_tree.png) | Dendrogram showing merges under the selected average linkage. |
| [`baseline_pca.png`](../outputs/clustering/member5/baseline_pca.png) | Two-dimensional projection of the baseline labels. |
| [`optimized_pca.png`](../outputs/clustering/member5/optimized_pca.png) | Two-dimensional projection of the selected labels. PCA helps display the groups. It did not select the winning configuration. |

## 3. Launching the application

### From the project root

| File | Purpose |
|---|---|
| [`City Hotel - Setup (optional).cmd`](../City%20Hotel%20-%20Setup%20%28optional%29.cmd) | First-time Windows entry point. Starts the setup helper after Python 3.13 x64 is installed. |
| [`tools/setup_hotel.py`](../tools/setup_hotel.py) | Prepares the environment and missing model files, checks a sample prediction and opens the app. |
| [`City Hotel - Browser.cmd`](../City%20Hotel%20-%20Browser.cmd) | Opens the application in a browser. Keep the console open and press Ctrl+C there to stop the server. |
| [`City Hotel - Desktop.cmd`](../City%20Hotel%20-%20Desktop.cmd) | Opens the desktop version in a Microsoft Edge app window. |
| [`Launch Hotel.cmd`](../Launch%20Hotel.cmd) | Selects the local Python environment for the launchers. |
| [`desktop/open_hotel.pyw`](../desktop/open_hotel.pyw) | Starts the local desktop session and manages the Edge window and server lifetime. |
| [`desktop/bell.ico`](../desktop/bell.ico) | Desktop icon. |
| [`desktop/README.md`](../desktop/README.md) | Desktop launch instructions. |

## 4. How a booking becomes a prediction

### From the project root

| File | Purpose |
|---|---|
| [`prepare_gui.py`](../prepare_gui.py) | Refits the two previously selected supervised models for local use and saves their pipelines. No new hyperparameter search is performed. |
| [`main.py`](../main.py) | FastAPI backend. Loads the saved pipelines, validates a reservation, constructs the model inputs and returns the rate and cancellation predictions. Also serves the interface and clustering views. |
| [`gui/index.html`](../gui/index.html) | Page structure, navigation, help dialog and script loading order. |
| [`gui/app.js`](../gui/app.js) | Routes between pages and provides shared tables, tabs and dataset display. |
| [`gui/booking.js`](../gui/booking.js) | Collects the manual or example booking, submits it to the backend and displays predictions and segments. |
| [`tests/test_hotel_gui.py`](../tests/test_hotel_gui.py) | Checks manual input, invalid or leaking fields, missing model files, report access and agreement with the saved pipelines. |

Local files generated during setup include `artifacts/gui/regression.joblib` for nightly rate and `artifacts/gui/classification.joblib` for cancellation. The live booking segments use K-Means and GMM. The hierarchical results appear in the analysis view.

## 5. GUI pages, design and saved results

### `gui`

| File | Purpose |
|---|---|
| [`build.py`](../gui/build.py) | Reads team experiment outputs and dataset summaries, builds the two JavaScript data files and prepares chart assets. |
| [`months.js`](../gui/months.js) | Generated monthly booking data for the overview. |
| [`reports.js`](../gui/reports.js) | Generated results used by the analysis, comparison and tuning pages. |
| [`results.js`](../gui/results.js) | Builds the clustering and tuning views and opens figures for closer inspection. |
| [`models.js`](../gui/models.js) | Shows supervised rankings, dimensionality reduction, evaluation charts, confusion matrices and model selection. |
| [`day.js`](../gui/day.js) | Controls scene lighting and renders the overview statistics and charts. |
| [`hotel.js`](../gui/hotel.js) | Draws the hotel illustration. |
| [`street.js`](../gui/street.js) | Builds the city street and transport scene. |
| [`bell.js`](../gui/bell.js) | Controls the ring-for-help interaction. |
| [`day.css`](../gui/day.css) | Styles the main scene and interface. |
| [`demo.css`](../gui/demo.css) | Styles the demo pages, tables, input forms and result layouts. |

### `tests`

| File | Purpose |
|---|---|
| [`test_hotel_reports.py`](../tests/test_hotel_reports.py) | Checks the GUI’s saved supervised results against the team’s source outputs. |

### `gui/hierarchy`

| File | Purpose |
|---|---|
| [`baseline_tree.png`](../gui/hierarchy/baseline_tree.png) | GUI copy of the baseline tree. |
| [`optimized_tree.png`](../gui/hierarchy/optimized_tree.png) | GUI copy of the selected tree. |
| [`baseline_pca.png`](../gui/hierarchy/baseline_pca.png) | GUI copy of the four-group projection. |
| [`optimized_pca.png`](../gui/hierarchy/optimized_pca.png) | GUI copy of the two-group projection. |

### `gui/plots`

| File | Purpose |
|---|---|
| [`05_pca_tradeoff.svg`](../gui/plots/05_pca_tradeoff.svg) | Shows the classification trade-off as the number of principal components changes. |
| [`pca_ridge.png`](../gui/plots/pca_ridge.png) | Shows how PCA affects Ridge regression. |
| [`classification_01_test_f1.svg`](../gui/plots/classification_01_test_f1.svg) | Compares cancellation F1 scores on the reserved test set. |
| [`classification_02_test_metrics.svg`](../gui/plots/classification_02_test_metrics.svg) | Compares classification metrics together. |
| [`classification_03_validation_vs_test.svg`](../gui/plots/classification_03_validation_vs_test.svg) | Shows how classification performance changed from validation to test. |
| [`classification_04_test_confusion_matrices.svg`](../gui/plots/classification_04_test_confusion_matrices.svg) | Breaks predictions into correct outcomes, missed cancellations and false alarms. |
| [`classification_05_test_roc_curves.svg`](../gui/plots/classification_05_test_roc_curves.svg) | Shows true-positive versus false-positive rates across thresholds. |
| [`classification_06_test_precision_recall_curves.svg`](../gui/plots/classification_06_test_precision_recall_curves.svg) | Shows the trade-off between catching cancellations and avoiding false alarms. |
| [`regression_01_test_rmse.svg`](../gui/plots/regression_01_test_rmse.svg) | Compares nightly rate prediction errors using RMSE. |
| [`regression_02_test_metrics.svg`](../gui/plots/regression_02_test_metrics.svg) | Compares regression test metrics together. |
| [`regression_03_validation_vs_test.svg`](../gui/plots/regression_03_validation_vs_test.svg) | Compares regression validation and test performance. |
| [`regression_04_test_baseline_vs_tuned.svg`](../gui/plots/regression_04_test_baseline_vs_tuned.svg) | Shows how tuning changed regression performance. |
| [`regression_05_test_prediction_errors.svg`](../gui/plots/regression_05_test_prediction_errors.svg) | Shows the distribution or pattern of rate prediction errors. |

These are display copies of team results. Member 5 integrated them into the GUI.

## 6. Reports and discussion preparation

### `docs`

| File | Purpose |
|---|---|
| [`Member_5_Report.docx`](../docs/Member_5_Report.docx) | Editable report on hierarchy, comparison and GUI. Milestone 1 has its own explanation in section 1 of this guide. |
| [`Member_5_Report.pdf`](../docs/Member_5_Report.pdf) | Formatted report. Pages 7–8 contain detailed tables, page 9 shows tuning effects, page 10 compares optimized methods and Appendix E examines booking overlap. |
| [`gui_discussion_guide.md`](../docs/gui_discussion_guide.md) | Study notes for explaining the application. |
| [`clustering/member5_comparison.md`](../docs/clustering/member5_comparison.md) | Markdown report with links to implementation and supporting results. |

### `docs/clustering/member5_figures`

| File | Purpose |
|---|---|
| [`booking.png`](../docs/clustering/member5_figures/booking.png) | Example prediction shown in the report. |
| [`selection.png`](../docs/clustering/member5_figures/selection.png) | Shows how candidate scores varied during hierarchical tuning. |
| [`shares.png`](../docs/clustering/member5_figures/shares.png) | Shows the proportion of bookings in each group. |
| [`tuning_effect.png`](../docs/clustering/member5_figures/tuning_effect.png) | Compares baseline and optimized silhouette and Davies–Bouldin scores. |
| [`timing_overlap.png`](../docs/clustering/member5_figures/timing_overlap.png) | Shows the GMM timing groups within each hierarchical segment. |

## 7. Shared files used by your work
These are key dependencies and team inputs. Keep the complete checkout for running the app.

### From the project root

| File | Purpose |
|---|---|
| [`README.md`](../README.md) | Project overview, setup instructions and TA demonstration steps. |
| [`requirements.txt`](../requirements.txt) | Python dependencies used by the project and setup. |
| [`.gitignore`](../.gitignore) | Excludes local and generated files from version control. |
| [`data/raw/H2.csv`](../data/raw/H2.csv) | City Hotel source records for dataset analysis. |
| [`data/preprocessed/train.csv`](../data/preprocessed/train.csv) | Shared training data used by the initial experiment. |
| [`src/clustering/common.py`](../src/clustering/common.py) | Aligns booking IDs and scores methods on common features and samples. |
| [`src/clustering/completion.py`](../src/clustering/completion.py) | Provides the shared clustering workflow imported by the Member 5 comparison script. |
| [`src/preprocessing/clustering/feature_contract.py`](../src/preprocessing/clustering/feature_contract.py) | Defines booking features such as stay length and total guests. |
| [`src/preprocessing/clustering/transformers.py`](../src/preprocessing/clustering/transformers.py) | Fits preprocessing and applies the same transformations to other bookings. |
| [`outputs/clustering/completion/comparison.csv`](../outputs/clustering/completion/comparison.csv) | Member 4’s K-Means and GMM scores, read by the combined comparison. |
| [`outputs/clustering/completion/assignments.csv`](../outputs/clustering/completion/assignments.csv) | Member 4’s booking labels for the overlap analysis. |
| [`docs/clustering/report.md`](../docs/clustering/report.md) | Member 4’s detailed clustering methodology and results. |
| [`src/preprocessing/regression/preprocessing.py`](../src/preprocessing/regression/preprocessing.py) | Shared preprocessing used to prepare the rate model. |
| [`src/preprocessing/classification/preprocessing.py`](../src/preprocessing/classification/preprocessing.py) | Defines expected classification inputs used by the booking server. |
| [`src/classification/experiment_utils.py`](../src/classification/experiment_utils.py) | Loads development records for the classification refit. |
| [`src/classification/refit_frozen.py`](../src/classification/refit_frozen.py) | Builds the previously selected classification pipeline. |

## 8. Local files outside the published version
The inspection also found untracked files. These are excluded from the published file list above.

- `desktop/Hotel.cs`, `desktop/package.py` and `desktop/server.py` are earlier desktop packaging files. The current desktop launcher uses `open_hotel.pyw`.
- `gui/hierarchy/cluster_profiles.csv`, `cluster_sizes.csv`, `dendrogram.png`, `model_comparison.csv` and `tuning_results.csv` are older local exports. Use section 2 for the current results.
- `debug.log` is a local diagnostic log.
