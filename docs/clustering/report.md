# City Hotel clustering report

The illustrated section for insertion into the team report is available as [editable Word](Member_4_Report.docx) and [matching PDF](Member_4_Report.pdf). It contains 18 report figures, a separate leakage audit, the three-algorithm comparison and an additional same-5,000-booking estimator-fitting-budget experiment. This Markdown file remains the technical implementation reference.

The report supplement is isolated in `outputs/clustering/report/`. Reproduce it with `python -m src.clustering.research.report_experiments` and `python -m src.clustering.research.report_figures`. The edited Word document is the current publication source; export that document to refresh the PDF. The original draft builder requires `python-docx` and `Pillow` and accepts `python -m src.clustering.research.build_report --output path/to/new-draft.docx`; it refuses to overwrite existing documents. Regenerating a draft does not reproduce later manual editorial changes. The experiment keeps the selected main configurations and preprocessing fitting scope fixed.

The submission configuration fits **K-Means with four booking-behaviour groups** and **a two-component Gaussian mixture of booking timing and stay length**. Each final model and baseline assigns every one of the **79,163 eligible H2 bookings**. The course calls for full-data K-Means where practical. The complete GMM fit is a separately justified descriptive choice. [Offline cluster explorer](../../outputs/clustering/completion/index.html) · [Assignment CSV](../../outputs/clustering/completion/assignments.csv) · [Course requirements](#course-requirements)

## Population and evaluation verdict

| Decision | K-Means | GMM |
|---|---|---|
| Earlier grouped development split | Valid for controlled comparisons and checking that centroids assign held-out bookings meaningfully. 44,329 fitting rows were insufficient for the final descriptive deliverable under §10. | Valid for checking held-out density and component assignments, provided likelihoods are compared within the same representation. A large holdout alone cannot validate the Gaussian assumptions or prove meaningful components. |
| Revised selection | Fit on the same 44,329 rows and score the same 9,499 validation bookings across new representations, cluster counts and simple rules. | Same populations, with independent timing, covariances and PCA choices. Assess stability and likelihood alongside operational usefulness. |
| Historical 9,501-booking clustering test | Preserve published frozen scores for the previous configuration only. | Preserve published frozen scores for the previous configuration only. |
| Final descriptive fitting | Fit centroids on all 79,163 eligible rows after freezing the configuration and preprocessing fit population. | Refit mixture weights, means and covariances on the same eligible predictor projection. This was practical and yields a complete report and one probability vector per booking. |

The 44,329 / 9,499 / 9,501 grouping limits repeated-input leakage within the inherited 63,329 training bookings. It does not impose temporal separation or eliminate aliases after feature removal. The revised validation reused an already examined population. No new untouched test is claimed. The published benchmark at [`64613329d2471e3e773d586559bde2753675dea7`](https://github.com/mariam-mhmaa/ML_Project/tree/64613329d2471e3e773d586559bde2753675dea7) retains the 185-run ledger, original figures, named segments, stability, permutation controls and independent test evidence for its then-frozen models. [Archived benchmark report](https://github.com/mariam-mhmaa/ML_Project/blob/64613329d2471e3e773d586559bde2753675dea7/docs/clustering/final_report.md) · [New configuration freeze](../../outputs/clustering/completion/freeze.json)

## Eligibility and leakage audit

- Read the raw H2 snapshot of 79,330 bookings in source order. Retain bookings with a positive recorded adult, child or infant count. Exclude **167** records with none, because person-based stay and party profiles are unreliable for those records. Retain duplicate bookings, zero-night records, and unusual but valid eligible records.
- Restore raw record **8456**, the one record excluded upstream for extreme ADR. It passes the party rule. The upstream cleaned set contained 79,162 rows. Clustering eligibility has no price term, so the complete cohort is one row larger. [Excluded booking IDs](../../outputs/clustering/completion/exclusions.csv) · [Coverage audit](../../outputs/clustering/completion/coverage.json)
- After selecting configurations, read the allowlisted predictor projection directly from raw H2. `ADR`, `IsCanceled`, reservation status/date, assigned room, deposit, booking changes, and identifier fields are absent. Former supervised-test predictor rows are present only in this isolated descriptive fit. The shared supervised test file was byte-hashed for integrity and was never loaded by the models. The supervised datasets, split and model workflows remain independent of the descriptive fits. No full-cohort fit result informed selection.
- All learned feature preparation, including imputation, standardization, category vocabularies, bounded comparisons and PCA, comes from the original 44,329 fitting rows. Only cluster estimators refit on all eligible transformed rows. This also respects the team's rule on refitting preprocessing on test data. Raw, shared, and supervised-derived file hashes matched before and after fitting.
- H2 fields describe the recorded booking snapshot. They may reflect amendments, so the models support retrospective segmentation. Real-time deployment at booking creation would require a verified input-time contract. Derived booking history appears only in the old K-Means baseline and post-fit profiles. The two optimized models use no history or nominal fields to make assignments. [Dataset authors' extraction and field definitions](https://repositorio.iscte-iul.pt/server/api/core/bitstreams/88f580a0-b8a6-4e35-9910-cba3968e3351/content)

## Targeted investigation and choices

The screen scored **69 configurations** (33 K-Means and 36 GMM, including four archived anchors and one K-Means inertia-only control). Each has native-space diagnostics, a common sample, fit time, occupied groups and two shared reference views. All estimators converged by their configured criteria. Eight candidates had three seed and three 80%-group-subset refits each. The archived 185 trials were retained for questions already answered, such as initialization and categorical weighting. Their historical native metrics remain as originally recorded. [Revised ledger](../../outputs/clustering/completion/search.csv) · [Stability runs](../../outputs/clustering/completion/stability/) · [Trial settings and references](../../outputs/clustering/completion/protocol.json)

The behaviour reference bounds lead time, stay length, weekend share, party, and recorded services, and the mixed reference assigns 75% of the maximum budget to that behavioural block and 25% to four nominal features. Neither is a candidate's native fit geometry. On both references Silhouette uses the same deterministic 3,000-booking panel per population. DBI and Calinski–Harabasz use the entire respective population. The native diagnostics use each pipeline's actual coordinates and remain valid within compatible representations. Inertia, AIC/BIC and density values carry the same restriction. The search considers these metrics together with convergence, membership shares, robustness, simplicity and original-unit profiles.

| Question | Finding | Decision |
|---|---|---|
| Did category geometry drive much of the old scores? | The previous eight-cluster K-Means gave **0.229 mixed / −0.055 behaviour** Silhouette in the new views. A direct rule based on market category gave **0.297 / −0.076**. The benchmark block permutation had already retained 0.207 of 0.279 no-history Silhouette. Fixed lead-time bands at 7, 30 and 90 days gave 0.019 mixed / 0.083 behaviour. | Give categories descriptive use after fitting. A market-led segmentation remains valid for a different business objective. |
| Which compact K-Means is useful? | Compared K=2–6 on five/six numerical features, a weakly weighted market contrast, bounded inputs and two PCA sizes. Bounded K=3 scored 0.218 behaviour / 0.111 mixed Silhouette and had minimum ARI 0.995. Compact K=4 scored 0.199 / 0.101 and had minimum ARI 0.993. Its additional group singled out larger parties. Behavioural K=2 had higher behavioural Silhouette (0.234) and coarser planning groups. | Select **five-feature K-Means at K=4** for service and party-size detail. Weak market weighting did not materially improve the matched four-group result. |
| Does clustering on fewer PCs help? | The mixed no-history representation gave 3 PCs at **60.03%**, 5 at **77.92%**, and 9 at **92.12%** variance. Five-PC K-Means at K=3 scored 0.204 behaviour / 0.136 mixed, with min ARI 0.976. Its groups were coarser and more associated with market (Cramér's V 0.544 vs 0.393 for compact K=4). The five-PC three-component GMM had group-replicate min ARI 0.634. | Use unreduced compact K-Means and GMM inputs for clear units and repeatability. Keep PCA for visualization. |
| Which GMM geometry and complexity are appropriate? | Tested two log-transformed timing fields, party or request additions, square-root timing, and compact mixed/PCA alternatives. The two-component full covariance fit achieved better timing-space BIC (235,474 vs 236,471) and a small validation likelihood gain over diagonal (−2.644 vs −2.648). It scored worse on both shared views and had min ARI 0.968 vs 0.975. Three timing components improved BIC further and weakened the broad timing interpretation and behavioural separation. | Select **two-component diagonal GMM** on standardized `log1p(LeadTime)` and `log1p(TotalNights)`, regularization 0.005. The diagonal covariance offers a stable and interpretable timing split with useful soft assignment. |

The selected K-Means uses standardized `log1p(LeadTime)`, standardized `log1p(TotalNights)`, standardized total guests after fit-median Children imputation, standardized `sqrt(TotalOfSpecialRequests)` with weight 0.65, and weekend share in original [0,1] units with weight 0.65. This preserves a weekend pattern without turning weekend share into a large spread term. Counts and highly skewed durations are transformed before Euclidean comparison. It uses k-means++ with 10 starts and retains the benchmark solver settings. GMM uses three starts and a covariance floor to prevent over-concentration. The two learned timing components differ in mean and variance; a distribution of repeated integer stays cannot be literally Gaussian, even after transformation.

The optimized models have many repeated encoded inputs across the development fit and validation under the more compact features. **5,558 / 9,499** for K-Means and **9,116 / 9,499** for GMM have an exact native alias in fit. Dropping these rows would severely change the booked-population question, especially for the two-input timing model. Treat the common metrics as evidence for retaining useful partitions of H2, with stronger reliance on group resampling and transparent profiles. They do not establish out-of-period performance or density generalization to unseen feature combinations.

## Baseline and optimized results

Numbers are Silhouette / Davies–Bouldin. The development and complete columns are different populations and purposes. Estimator fitting times were measured with two threads and exclude preprocessor fitting and scoring.

| Model | Reused validation behaviour | Reused validation mixed | Complete H2 behaviour | Complete H2 mixed | Full fit seconds |
|---|---:|---:|---:|---:|---:|
| K-Means baseline | 0.055 / 3.040 | 0.045 / 3.369 | 0.077 / 4.216 | 0.058 / 4.213 | 0.686 |
| K-Means optimized | 0.199 / 1.738 | 0.101 / 2.528 | 0.209 / 1.711 | 0.101 / 2.473 | 0.237 |
| GMM baseline | 0.153 / 2.202 | 0.057 / 3.310 | 0.127 / 2.341 | 0.051 / 3.954 | 1.134 |
| GMM optimized | 0.297 / 1.605 | 0.132 / 2.697 | 0.283 / 1.555 | 0.127 / 2.662 | 0.318 |

The optimized full fits retained the development partitions on the common validation rows with ARIs **0.993** (K-Means) and **0.963** (GMM), and the weakest matched cluster Jaccards were **0.981** and **0.961**. The earlier numerical GMM baseline had refit ARI **0.443**, showing that its four-component profile is much more population-sensitive. Full-fit GMM membership remains ambiguous for **14.15%** of bookings at maximum responsibility below 0.8, rising to **23.19%** within the near-arrival hard group. Mean full-fit entropy is 0.296 on [0,1]. These probabilities are model-based, and the two optimized model families agree only partially on assignments (ARI 0.271). [Full comparison CSV](../../outputs/clustering/completion/comparison.csv) · [Drift, density and uncertainty evidence](../../outputs/clustering/completion/results.json)

## Booking segments and practical interpretation

| Model and cluster | Bookings | Median lead days / nights | Operational profile |
|---|---:|---:|---|
| K-Means 0 · Longer stays with requests | 20,211 (25.5%) | 84 / 3 | Mean 1.35 requests and 3.60 nights. Review service staffing for longer stays. |
| K-Means 1 · Larger parties | 9,362 (11.8%) | 73 / 3 | Mean 3.22 guests. About 51% have a child or infant among bookings with known composition. Review family-room and bedding demand. |
| K-Means 2 · Short-notice short stays | 14,543 (18.4%) | 5 / 1 | Direct and corporate channels are overrepresented in the profile. Consider late inventory pickup and room turnover. |
| K-Means 3 · Advance bookings with few requests | 35,047 (44.3%) | 120 / 3 | Group bookings and offline agents are common. Review advance block demand and allow for later requests. |
| GMM 0 · Advance arrivals | 60,402 (76.3%) | 109 / 3 | Broad advance component, useful for planned occupancy and staffing. |
| GMM 1 · Near-arrival bookings | 18,761 (23.7%) | 6 / 2 | Direct bookings are 16.8% versus 7.7% overall. Use soft membership when pickup responsibility is divided between the two components. |

Segments describe bookings rather than unique people. Profiles use original units, and category differences are associative. They support operational hypotheses. They cannot establish cause, forecast business impact, or certify segments for a different hotel or future booking mix. Hard K-Means assignments simplify gradual transitions, while GMM reports them as responsibility values. [Explorer and original-unit distributions](../../outputs/clustering/completion/index.html#explore)

## Why PCA showed bands

Integer nights already generate horizontal stripes on the original lead–nights plot. In the 3,000-booking complete-cohort panel there were **1,179** distinct lead–night pairs. The uncompressed two-input GMM PCA also shows 1,179 distinct locations to 10 decimals while retaining **100%** of variation, so even a lossless rotation produces bands. The compact five-input K-Means has 2,298 projected locations to 10 decimals and the two plotted axes retain **63.76%** of its input variance. Discrete guest and request counts contribute repeated coordinates. The common mixed PCA preserves **37.51%**, with MarketSegment supplying 57.1% of squared PC1 loadings and lead time supplying 71.5% on PC2. The old common PCA kept **35.86%**. Its history flag, market and customer type accounted for 86.4% of squared PC1 and 94.8% of squared PC2 loadings together. Discrete shifts on those fields, repeated counts and omitted directions all contribute to the bands. The figures retain all panel observations without jitter, with actual fitted centers in model coordinates and 90% projected Gaussian contours for GMM. The original booking-axis and common views supply context for overlap. [Loading audit](../../outputs/clustering/completion/projection_loadings.json) · [K-Means projection](../../outputs/clustering/completion/figures/kmeans_optimized_projections.png) · [GMM projection](../../outputs/clustering/completion/figures/gmm_optimized_projections.png)

## Open, reproduce and integrate

Open `outputs/clustering/completion/index.html` directly in a browser. Start with **What the models found**, then choose the algorithm, configuration, cluster and plot view. The explorer works offline and requires no fitted artifacts. The evidence area includes projections, elbow and count investigation, covariance and uncertainty plots, profiles, and quantitative comparisons.

From a Git checkout with the [pinned project environment](../../README.md#setup), the normal demo and verification commands are:

```powershell
python -m src.clustering.completion restore
python -m src.clustering.completion assign --algorithm kmeans --input outputs/clustering/completion/demo_bookings.csv
python -m src.clustering.completion assign --algorithm gmm --input outputs/clustering/completion/demo_bookings.csv
python -m unittest discover -s tests -v
python -m src.clustering.completion_dashboard
```

Restoration uses the recorded freeze to reproduce all fitted pipelines locally. It verifies every hard assignment and GMM probability against the published CSV. It verifies the protected source bytes first. For independent reproduction of the research in a separate checkout with an empty `outputs/clustering/completion/` folder, use:

```powershell
python -m src.clustering.completion_study screen
python -m src.clustering.completion_study stability kmeans-bounded_numeric-3-lloyd-10 kmeans-behaviour-2-lloyd-10 kmeans-compact-4-lloyd-10 kmeans-pca5-3-lloyd-10 gmm-timing-2-diag-0.005-3 gmm-timing-2-full-0.005-3 gmm-timing_party-2-diag-0.005-3 gmm-pca5-3-tied-0.005-3
python -m src.clustering.completion freeze
python -m src.clustering.completion full
python -m src.clustering.completion_dashboard
```

Use the pinned Python and numerical libraries for exact restored assignments. Refit group matches can permute labels under another stack. Build the submission ZIP from checked-out files with the expected bytes and exclude `.joblib`, local artifacts and clustering caches. Use `outputs/clustering/completion/` for the submitted results. Compact historical comparison, search, geometry and permutation evidence lives in `outputs/clustering/review_benchmark/`. The pinned benchmark commit contains the complete earlier source and output tree. [Course requirements](#course-requirements) · [Recorded automated tests](../../outputs/clustering/completion/test_results.txt) · [Verification record](../../outputs/clustering/completion/verification.json)

### Hierarchical and team GUI handoff

The GUI can open the generated HTML or display `comparison.csv`, `coverage.json`, and `models/<configuration>/profiles.csv`. The Python interface `src.clustering.completion.load_descriptive_model(algorithm, role="optimized")` loads a verified saved sklearn pipeline for ordinary H2 booking inputs. Fit jobs are separate from inference. The [archived handoff](https://github.com/mariam-mhmaa/ML_Project/blob/64613329d2471e3e773d586559bde2753675dea7/docs/clustering/final_integration.md) documents the benchmark interfaces. Current integrations should use the commands and tables in this report.

Member 5's hierarchical baseline, optimized assignments, comparison and dendrograms are now included in `outputs/clustering/member5/`. The [three-algorithm comparison](member5_comparison.md) explains its fitting subset and assignment rule. The team GUI in `main.py` and `gui/` displays the saved comparisons and loads the verified clustering pipelines. Run `python -m src.clustering.completion compare-hierarchical --partition validation --input path/to/assignments.csv` for the 9,499 validation IDs or use `--partition complete_descriptive` for all 79,163 eligible IDs when checking subsequent hierarchical exports. Course ZIP assembly, the recorded submitted SHA and the live demonstration remain team delivery steps.


## Course requirements

| Authority | Check | Evidence location |
|---|---|---|
| Course §§6, 10, 16 | H2-only, outcome-independent attributes, task-specific cleaning and encodings, reproducible selection and leakage audit | This report and `outputs/clustering/completion/protocol.json` |
| Course §10 | Fit K-Means on the full dataset where practical | Final eligible H2 fitting counts and coverage audit |
| Course §§10–12 | Compare baseline and tuned K-Means and GMM, justify counts and search, report Silhouette, Davies–Bouldin and runtime | Same-row development ledger and complete-cohort descriptive comparison |
| Course §§9–10 | Distinguish model PCA from 2-D visualization, report retained variance and interpret segments | This report, projections and explorer |
| Course §§10, 18–20 | Third algorithm, optimized hierarchical run and practical dendrogram | [Member 5 comparison](member5_comparison.md), `outputs/clustering/member5/` and the combined team GUI |
| Course §§5, 13, 17–18 | Runnable analysis, reproducible local fit and artifact-backed inference, usable viewer, keep serialized pipelines out of the ZIP | Completion commands, frozen configuration, CLI, HTML and clean-checkout checks |
| Team workflow and evaluation practice | Protect the supervised split and fit preprocessing on approved development rows. Keep the revealed benchmark test separate from revised selection | Isolation audit, pinned benchmark and explicit validation/descriptive labels |
| Contribution choice | Provide comprehensive GMM assignments as well as full K-Means coverage and compare both baselines on that same cohort | Complete-cohort outputs and per-booking assignment ledger |

The supplied project description is the authority for course items. Sections 9 and 18 also require supervised PCA/LDA work and the combined application, which remain team responsibilities. The complete-cohort GMM fit is a contribution choice. The model-selection split, reference geometries, coverage definition and cluster naming are methodological choices documented in the report.

## Repository layout and historical evidence

| Location | Purpose |
|---|---|
| `docs/clustering/report.md` | Methods, results, interpretation, requirements, reproduction and team integration |
| `src/clustering/completion.py` | Freeze, complete-cohort fitting, restore, inference and hierarchical comparison CLI |
| `src/clustering/completion_study.py` | Reproducible targeted screen and validation stability |
| `src/clustering/completion_dashboard.py` | Offline explorer and figure generation |
| `src/clustering/common.py`, `evaluation.py`, `profiles.py`, `visualizations.py` | Shared fitting, scoring, original-unit profiles, file I/O and rendering |
| `src/clustering/configs/` | Feature definitions, selected configurations and names |
| `src/clustering/research/` | Supporting experiment scripts (supplementary investigation, temporal review, report figures); not needed to fit or use the final models |
| `src/preprocessing/clustering/` | Grouped population, input contract, feature engineering and fitted transforms |
| `outputs/clustering/completion/` | Current assignments, comparison, metrics, plots, explorer and verification |
| `outputs/clustering/review_benchmark/` | Compact numerical evidence from the historical benchmark and the original completion freeze |
| `artifacts/clustering/completion/` | Locally regenerated fitted pipelines, excluded from Git and the submitted ZIP |

The shared Milestone 1 preprocessor and its original baseline entry point remain for existing team consumers. The archived Phase 0-2 reports and the former `final_*` runners can be retrieved from the pinned benchmark commit. The 69-trial completion ledger, its projections, profiles and selected configurations retain their recorded results. The cleanup extracted common helpers, removed superseded runners and duplicate outputs, and consolidated the report. A maintenance entry in the active freeze maps the original freeze to the current implementation fingerprints. The freeze enforces the data and model-defining files; the Python source fingerprints it records are for reference only, and `restore` proves the current code reproduces every published assignment. The recorded assignment digest and historical selection protocol are retained for comparison after restoring the models.

## Source-field audit reference

This table records the original screening rationale. The final selected feature sets and post-fit profiling choices are specified above. Historical candidate labels in this table describe the initial screen.

| # | H2 source field | Type | Proposed use | Timing, coverage and modelling decision |
| ---: | --- | --- | --- | --- |
| 1 | `IsCanceled` | Binary outcome | Blocked | Current booking cancellation outcome. The existing supervised split used it for stratification before this workflow. It may be described only after a final clustering freeze if approved. |
| 2 | `LeadTime` | Integer days | Core | Days between PMS entry and scheduled arrival. A possible arrival amendment can change the interval. Compare raw and log forms on fixed rows. |
| 3 | `ArrivalDateYear` | Integer calendar | Source only | Reconstruct scheduled arrival and audit temporal coverage or drift. Direct inclusion could split different recording periods and partial years. |
| 4 | `ArrivalDateMonth` | Ordered circular calendar | Conditional | Scheduled arrival season. Compare omission with a sine/cosine pair using one joint weight. Assess time coverage and stability before attributing season effects. |
| 5 | `ArrivalDateWeekNumber` | Integer calendar | Source only | Calendar cross-check if the week convention is verified. Avoid redundant use alongside month or date features. |
| 6 | `ArrivalDateDayOfMonth` | Integer calendar | Source only | Date validation and temporal stress tests. Numerical closeness across month boundaries has no useful direct interpretation. |
| 7 | `StaysInWeekendNights` | Integer nights | Core | PMS describes booked or stayed weekend nights. Use the recorded value as a stay characteristic and avoid promises that it is the original reservation or an observed completed stay for every row. Compare original counts with total plus weekend share. |
| 8 | `StaysInWeekNights` | Integer nights | Core | Same source and timing caveat as weekend nights. Both counts are available for profile interpretation and zero-night diagnostics. |
| 9 | `Adults` | Integer people | Core | Recorded party composition may reflect amendments. Retain known counts when imputing missing children. Zero adults can coexist with positive child or baby counts. |
| 10 | `Children` | Nullable integer people | Core | Count includes payable and nonpayable children. Fit the median on fitting rows before computing party size. Preserve a missing indicator for audit and reject invalid observed counts. |
| 11 | `Babies` | Integer people | Core | Recorded infant count. Rare extremes warrant review. A child-presence flag combines children and babies for the first candidate. |
| 12 | `Meal` | Nominal | Core | Recorded meal package can be amended. Strip whitespace. The dictionary describes `SC` and `Undefined` as no meal package, which is distinct from missing input. Investigate the rare full-board category before grouping. |
| 13 | `Country` | Nominal | Profile only initially | Recorded origin code. Use documented `TMP → TLS`, `CN → CHN` normalization and explicit Unknown. Consider a separate Portugal/other/unknown or defensible regional sensitivity if an operational use is agreed. |
| 14 | `MarketSegment` | Nominal | Core | Booking market designation. `Undefined` is an observed source category. Compare removing it or substituting channel and avoid giving near-overlapping acquisition variables full weight together. |
| 15 | `DistributionChannel` | Nominal | Conditional | Booking acquisition channel. Near-redundant with MarketSegment in development data. Test substitution or bounded joint contribution. Avoid interpreting an identifier or order from category codes. |
| 16 | `IsRepeatedGuest` | Binary | Core with ablation | The paper infers repeat status from a customer profile created before the booking. It is a proxy for recorded history. Leave unscaled initially and compare dropping it alongside historical counts. |
| 17 | `PreviousCancellations` | Integer count | Core with ablation | Counts prior bookings with the same profile that were canceled. No linked profile results in zero. Use as historical behaviour only. Avoid interpreting the count as a history of the current booking. |
| 18 | `PreviousBookingsNotCanceled` | Integer count | Core with ablation | Prior same-profile bookings recorded as non-canceled. A prior non-canceled booking does not certify a completed stay. No linked profile also yields zero. |
| 19 | `ReservedRoomType` | Nominal anonymized code | Core | Room type recorded as reserved. Amendments may affect it. Use nominal encoding and describe observed codes without inferring room quality or price tiers. |
| 20 | `AssignedRoomType` | Nominal anonymized code | Blocked | Operational assignment may reflect overbooking or a customer request. H2 does not give an assignment timestamp or a decision cutoff that supports its use here. |
| 21 | `BookingChanges` | Integer count | Blocked | Counts amendments up to check-in or cancellation. The current booking outcome can determine exposure to accumulating changes. A common-cutoff count would require event-level data. |
| 22 | `DepositType` | Nominal | Blocked | Derived from lodging transactions observed before arrival or cancellation and relative to cost of stay. Payment observation windows and cost both undermine the outcome-independent contract. |
| 23 | `Agent` | Nominal identifier | Excluded | Anonymized travel agency identifier. High cardinality, missingness and channel overlap make it unsuitable as a direct metric dimension. |
| 24 | `Company` | Nominal identifier | Excluded | Anonymized booking or paying entity. Very sparse and identifier-like. Avoid direct numeric use and customer matching. |
| 25 | `DaysInWaitingList` | Integer days | Conditional, deferred | Measures elapsed time to confirmation and is only complete after that event. Require a consistent window, meaning of zero for non-confirmation, and comparable coverage across booking paths before any model test. H2 alone does not establish those conditions. |
| 26 | `CustomerType` | Nominal | Core | PMS booking class includes transient, transient-party, contract and group. It describes reservation arrangements. Test contribution jointly with acquisition features and avoid inferring a unique guest type. |
| 27 | `ADR` | Real monetary rate | Blocked | Lodging transaction rate, team regression target and prohibited feature. Historical price-based record exclusion is a separate cohort issue. |
| 28 | `RequiredCarParkingSpaces` | Integer count | Core with ablation | Recorded parking requirement. Start with an unscaled binary flag and retain counts for profiles. Compare count, omission and bounded weight. |
| 29 | `TotalOfSpecialRequests` | Integer count | Core with ablation | Number of requests recorded in the PMS. The extract does not give request timestamps or content. Audit influence and interpret as recorded requests. |
| 30 | `ReservationStatus` | Nominal outcome | Blocked | Final status such as cancellation, no-show or checkout. Exclude from fitting, splitting, reference scores and shortlist review. |
| 31 | `ReservationStatusDate` | Date outcome | Blocked | Date of the final status. Exclude it and elapsed-time derivatives. Use only arrival-calendar data for temporal diagnostics and splitting. |
