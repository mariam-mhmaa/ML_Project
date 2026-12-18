# Phase 2 K-Means investigation

## Executive summary

K-Means was fitted on all **44,329** approved training bookings for the fresh baseline, the K=1–10 sweep, 19 feature contrasts at K=4 and the larger-panel confirmations. Predictions, Davies–Bouldin (DBI), Calinski–Harabasz (CH), cluster sizes and booking profiles used all **9,499** validation bookings. The independent 9,501-booking clustering test remained locked. The supervised test remained outside the workflow.

The mixed **K=4 baseline** finds three broad booking segments and a fourth cluster containing only bookings with recorded history. Its primary reference Silhouette is **0.1195** and its no-history reference Silhouette is **0.0179** on the same 3,000 rows. The history-free K=4 model distributes bookings across four larger segments, improves the no-history score and loses separation in the primary reference. Mixed K=2 offers a simpler division with good separation under both references. Several native-score improvements at higher K isolate a small history subgroup. These results support keeping multiple candidates for Phase 3.

## Population and fixed evaluation

The study explicitly opens manifest `h2-987be5f609f33094` with the original eligibility policy, SHA-256 fingerprints and group assignments. It never calls the population builder or requests the clustering test partition. Bookings, fitting assignments and validation assignments are linked by stable booking IDs and one-based raw record numbers. Every ordinary study fit used the full fitting population. Only the stability exercise used subsets, drawing entire eligible-input groups.

Before computing candidate scores, the runner fitted two geometries on all fitting bookings. Their configs, fitted feature manifests, hashes and exact ordered panel IDs are saved in the [frozen reference and panels](../../outputs/clustering/phase2/frozen/reference_and_panels.json).

| Group | Within-group weighting and fitted transforms | Primary budget | No-history budget |
| --- | --- | ---: | ---: |
| Booking | LeadTime, MarketSegment and CustomerType weighted by one third each. LeadTime uses log1p and a p99 bound of 451 days before transformation. | 0.20 | 0.25 |
| Stay | TotalNights and WeekendRatio weighted by one half each. TotalNights uses log1p and a fitted bound of 9 nights. WeekendRatio stays in [0,1]. | 0.20 | 0.25 |
| Guests | TotalGuests and HasChildren weighted by one half each. Guest total clips at 4 after fit-only Children median imputation. | 0.20 | 0.25 |
| History | HasRecordedHistory alone. | 0.20 | Removed |
| Service | Meal, ReservedRoomType, HasParkingRequest and TotalOfSpecialRequests weighted by one quarter each. Special requests clip at 3. | 0.20 | 0.25 |

The budgets apply to maximum squared distances. Scalars use the square root of their effective budget. Full one-hot blocks also use the factor `1/sqrt(2)` so two distinct category slots have the same match penalty. Dedicated missing and unseen slots are retained in the references. The 39-column primary reference matches the Phase 1 fitted geometry. The fixed secondary has 38 columns. In 10,000 distinct-row pairs from the full validation set, booking behaviour contributed 41.7% of mean primary squared distance, followed by service (24.0%), history (14.0%), stay (11.6%) and guests (8.7%). In the no-history reference, booking accounts for 48.5%. The secondary is a sensitivity analysis with the four retained budgets rescaled equally.

Silhouette uses two uniform validation panels without replacement, drawn at seed 42. Panels contain 3,000 and 5,000 rows and are derived independently from the same ordered validation manifest. The ordered ID hashes begin `fc76496f` and `39a74705`. Compare candidate Silhouette scores only within the same panel and geometry. DBI and CH use all 9,499 rows regardless of panel. All three metrics use Euclidean coordinates and published scikit-learn implementations. Shared cached pair distances are float64 and tested against direct Silhouette calculations. The runner records full-validation and panel counts per cluster and leaves a score undefined if the label count is invalid or the panel omits a cluster. K=1 was logged for fit inertia only.

## Fresh baseline

The 33-column Phase 1 mixed representation uses fit-only Children median imputation, log1p plus standardization for LeadTime, TotalNights and TotalPreviousBookings, standardization for TotalGuests and request count, natural scales for ratios and flags, and observed-level full one-hot for MarketSegment, CustomerType, Meal and ReservedRoomType. No baseline validation row used the missing or unseen fallback for these four fields. All per-field counts remain in the run evidence.

Estimator parameters were `n_clusters=4, init=k-means++, n_init=10, max_iter=300, tol=1e-4, random_state=42, algorithm=lloyd`. The model took **0.582 s** to fit, with **2.187 s** to build the two native matrices and **1.661 s** for predictions and scoring including first construction of the panel distances. It used 26 iterations, below the configured cap, and recorded zero warnings. The fitted inertia was **206,300.41**. Reloading the ordinary-booking-input pipeline reproduced all validation predictions. [Baseline run](../../outputs/clustering/phase2/runs/a45b014f5e594508b20039c0610f88b3/evaluation.json) · [Full validation profiles](../../outputs/clustering/phase2/runs/a45b014f5e594508b20039c0610f88b3/validation_profiles.csv)

| Space | Silhouette, 3,000 | DBI | CH |
| --- | ---: | ---: | ---: |
| Native | 0.1767 | 1.7219 | 1,440.15 |
| Primary | 0.1195 | 2.4832 | 1,072.30 |
| No-history | 0.0179 | 3.6759 | 560.20 |

| Cluster | Fitting rows | Validation rows | Original-unit validation profile |
| ---: | ---: | ---: | --- |
| 0 | 8,244 | 1,594 (16.8%) | Mean lead time 14.5 days, 1.62 nights, 1.60 guests. Parking requested by about 5%. |
| 1 | 18,966 | 4,409 (46.4%) | Mean lead time 155.0 days, 3.00 nights and 0.14 requests. Offline agents/tour operators are the largest market category at 36%. |
| 2 | 13,467 | 2,910 (30.6%) | Mean 3.70 nights, 2.40 guests and 1.30 requests. About 18% report children or babies and 89% use online agents. |
| 3 | 3,652 | 586 (6.2%) | 100% recorded history, roughly one prior cancellation and 2.12 prior non-canceled bookings on average. Group bookings are 54% of this cluster. |

In the native geometry, booking and service contribute 28.8% and 25.9% of the sampled mean squared distance, with history at 15.2%. The observed maximum native history contribution is about **189**, compared with maxima of 20–47 for the other groups. Among mismatching history pairs the mean native contribution is **14.82**. The rare high distances help explain the history cluster despite the moderate overall average. The baseline accommodates a potentially useful recorded-history segment. Its practical scope depends on what the hotel can do with the recorded history proxy.

## Cluster-count sweep

| K | Inertia | Native Silhouette | Primary Silhouette | No-history Silhouette | Smallest share |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | 311,952 | — | — | — | 100% |
| 2 | 267,194 | 0.1527 | 0.1100 | 0.1265 | 40.9% |
| 3 | 233,120 | 0.1678 | 0.0956 | 0.1056 | 16.7% |
| 4 | 206,300 | 0.1767 | 0.1195 | 0.0179 | 6.2% |
| 5 | 191,145 | 0.1809 | 0.1093 | −0.0028 | 1.1% |
| 6 | 176,787 | 0.1705 | 0.1119 | 0.0090 | 1.1% |
| 7 | 162,990 | 0.1611 | 0.0766 | 0.0026 | 1.1% |
| 8 | 154,985 | 0.1677 | 0.0555 | 0.0037 | 1.1% |
| 9 | 148,178 | 0.1606 | 0.1184 | 0.0542 | 1.0% |
| 10 | 142,768 | 0.1641 | 0.0803 | 0.0344 | 1.0% |

The inertia decrement diminishes around K=4–5 without a unique elbow. K=5 improves native Silhouette over K=4 by 0.0042, while the primary and secondary Silhouettes decrease. K=9 is close to K=4 on the primary score and has lower primary DBI (2.326 vs 2.483), but includes a cluster of 96 bookings. K=2 gives the strongest no-history Silhouette of the mixed sweep and the largest primary CH (1,138), with a coarser two-segment result. K=3 offers another non-tiny solution. These differences drove the shared 5,000-panel follow-up on K=2, 3, 4, 5 and 9. [Elbow](../../outputs/clustering/phase2/figures/elbow.png) · [Metric curves](../../outputs/clustering/phase2/figures/cluster_count_metrics.png) · [Cluster sizes by K](../../outputs/clustering/phase2/figures/cluster_count_sizes.png)

## Feature and preprocessing contrasts

All one-change contrasts used K=4, the complete fitting population, 10 starts and the same 3,000-row panel. The smaller and more granular follow-up settings used the same 5,000-row panel for each listed candidate. The complete table includes every feature config, hashes, runtime, cluster sizes, scores and artifact locations. [Comparison CSV](../../outputs/clustering/phase2/comparison.csv) · [Planned targeted follow-up](../../src/clustering/configs/phase2_followup.json) · [Ablation plot](../../outputs/clustering/phase2/figures/feature_ablation.png)

| Investigation | Observed result |
| --- | --- |
| History | Counts-only history scores 0.0682 primary and 0.0898 no-history, and leaves a 1.0% niche. Repeat alone, history flag, omitted history, quarter group weight and bounded history score about 0.072 primary and 0.094 no-history. The smallest cluster in those five is roughly 11%. Omitting history raises native Silhouette (0.1873) relative to baseline (0.1767), while the primary and secondary change in opposite directions. |
| Parking | Original count, removal, and quarter weight all yield primary scores near 0.1195 and practically identical cluster shares at K=4. Validation parking prevalence remains around 2–5% across clusters. Parking did not create the observed small baseline cluster. |
| Categorical booking behaviour | DistributionChannel substitution and MarketSegment removal raise native Silhouette but reduce the primary score to 0.1128 and 0.1117. Removing CustomerType is a smaller primary change (0.1182) and leaves the history sensitivity. MarketSegment and DistributionChannel were not combined, given Phase 0 redundancy. |
| Stay | Original weekday/weekend counts with log1p and standardization reduce primary Silhouette to 0.0769 and raise the no-history score to 0.1025. At K=4 the solution has a 1.2% group. The transformed raw night counts change both the representation and allocation of distance across stay dimensions. |
| Guests | Raw adults/children/babies improve the native score (0.1877) but reduce both reference scores. TotalGuests with ChildRatio or TotalGuests alone yield primary scores near the baseline, preserving the history-sensitive result. |
| Scaling | LeadTime log+min–max gives primary 0.0872 and log+robust gives 0.1120. Raw standardized LeadTime gives 0.0319 with a 1.2% cluster. Bounding sparse log-transformed history improves the no-history reference at K=4, giving values close to the other history controls. |

The reduction experiments introduced exact encoded duplicates across fitting and validation even though all 15-field grouping keys stayed partition-disjoint. The baseline has 5 validation collisions, the bounded history confirmation has 14, and the no-history representation has 284 (2.99%). These counts use exact equality of fitted native vectors and count each validation record once. Phase 3 should report a collision sensitivity on predefined validation rows while preserving the approved split and panel as the primary comparison. Dropping a variable may make genuinely different bookings identical in a candidate’s representation.

## Shared 5,000-row confirmation and shortlist

| Candidate | Native Silhouette | Primary Silhouette | No-history Silhouette | Primary DBI | Smallest validation share |
| --- | ---: | ---: | ---: | ---: | ---: |
| Mixed K=2 | 0.1529 | 0.1135 | 0.1293 | 2.678 | 40.9% |
| Mixed K=4 | 0.1734 | 0.1218 | 0.0241 | 2.483 | 6.2% |
| History omitted K=3 | 0.1793 | 0.0928 | 0.1057 | 3.074 | 18.2% |
| History bounded K=3 | 0.1756 | 0.0930 | 0.1057 | 3.073 | 18.2% |
| History omitted K=4 | 0.1860 | 0.0729 | 0.0935 | 2.862 | 10.8% |
| Mixed K=5, diagnostic | 0.1795 | 0.1126 | 0.0022 | 2.448 | 1.1% |
| Mixed K=9, diagnostic | 0.1578 | 0.1169 | 0.0519 | 2.326 | 1.0% |

- **Mixed K=2** is a coarse, interpretable control. The 59.1% cluster averages 126 days before arrival, 2.30 nights and 0.21 requests. The other averages 90 days, 3.84 nights and 1.10 requests. This is the strongest no-history separation of the matched confirmations.
- **Mixed K=4** is the history-sensitive benchmark. It has the highest primary Silhouette in the matched confirmation and the most stable four-cluster partition tested. Its smallest cluster is defined by recorded history, so use the other profiles and the no-history geometry when judging breadth.
- **History omitted K=3** is a promising intermediate segmentation. It separates longer-lead, low-request bookings from short-lead short stays and longer stays with more requests. Bounded history at K=3 produces almost identical reference scores and keeps historical information in a limited form. Both need additional stability work before a choice.
- **History omitted K=4** is a contrast for broader guest-composition profiling. It separates a larger-party cluster that averages 3.25 guests and 3.37 nights. Its four clusters show more sampling sensitivity than mixed K=4.
- **Mixed K=5** diagnoses the apparent native gain. It splits the original history cluster into 100 and 473 bookings, each with 100% recorded history. The smaller subgroup averages 13 lead days, 1.11 guests and 1.57 nights. Its 17% parking prevalence is descriptive and does not establish parking as the cause of the split. Mixed K=9 improves primary DBI but its 96-booking minority and weaker no-history separation do not justify that granularity yet.

Original-unit profiles do not imply customer-level identity, causality or campaign effectiveness. The common PCA chart uses the same 3,000 validation bookings in each panel. It explains **22.09%** and **13.77%** on its first two components, for **35.86%** in total. Its visible bands and overlaps describe the projection and source geometry. The heatmap gives original-unit means and proportions. [Common PCA](../../outputs/clustering/phase2/figures/common_pca.png) · [Profile heatmaps](../../outputs/clustering/phase2/figures/cluster_profiles.png) · [Baseline sizes](../../outputs/clustering/phase2/figures/baseline_sizes.png)

## Stability

For each of three anchoring candidates, four additional full-fitting runs changed only the K-Means seed (17, 31, 73, 101) with ten starts per run. Four more runs sampled 80% of fitting groups without replacement, then refitted preprocessing and the estimator at seed 42. Those subsamples used 35,104–35,452 bookings. Each stability summary is the mean and sample SD across ten pairwise ARIs from the original and its four corresponding perturbations on the same full validation set. Cluster matches maximize total Jaccard overlap. Their CSVs also report share changes and means of seven original booking features.

| Candidate | Initialization ARI, mean ± SD | Group-subset ARI, mean ± SD | Lowest group-subset cluster Jaccard |
| --- | ---: | ---: | ---: |
| Mixed K=2 | 0.937 ± 0.066 | 0.917 ± 0.067 | 0.916 |
| Mixed K=4 | 0.999 ± 0.001 | 0.982 ± 0.006 | 0.965 |
| History omitted K=4 | 1.000 ± 0.000 | 0.798 ± 0.229 | 0.183 |

The mixed K=4 history cluster had minimum subsample Jaccard of 0.997. Across its matches, the largest shift in mean lead time was 0.77 days. History omitted K=4 retained four nonempty groups on every run, yet the smallest group had minimum Jaccard 0.183 and one matched lead-time mean moved by 17.6 days. Its lowest pairwise group-subset ARI was 0.529. The repeatable initialization result therefore leaves substantial sampling uncertainty. [Stability records and matched profile paths](../../outputs/clustering/phase2/followup_results.json)

## Execution, verification and limitations

The completed registry contains **47 scored fits**, including the inertia-only K=1 fit, and **24 stability fits**. No registered Phase 2 fits failed or were invalidated, no eligible Silhouette run missed a cluster on its panel, and no model reached its 300-iteration cap. Full-fitting estimator runs took roughly 0.10–1.53 seconds. The baseline and first 5,000-row confirmation show the cost of populating the shared distance cache (1.66 s and 4.22 s for prediction plus scoring). Cached geometry reduced many later scoring runs to well below a second. These timings come from the local Windows machine using two native threads, and vary with cache state and concurrent work. Accurate run-level warnings, timings, partition sizes and digests are in the SQLite registry and comparison export.

The batch runner reuses Phase 1 preprocessing, population checks, profiling, metrics, serialization and the central SQLite registry. It adds an in-process cache that keys prepared matrices by manifest, ordered fitting IDs, complete preprocessing config and file-level implementation hashes. Only two native transformations and four panel-distance arrays are retained. Scored runs save configuration, metrics, diagnostics and compact profiles. Detailed baseline and selected diagnostic/shortlist runs also save full profiles, fitting and validation assignments, a feature manifest, distance contributions and a reload-verified artifact. Completed runs can be reused on an exact study key. Failed and interrupted runs remain in the registry. Stability summaries publish atomically once assembled. Earlier scoring evidence keeps its recorded source hashes. Rendered charts and the human-readable comparison table are regenerated from saved results.

The five added tests check secondary reference invariance, contrast config integrity, cached metric agreement and panel identity, exact encoded collision counts, and seed/whole-group alignment. The full repository test suite passed **55 tests**. The protection check confirms all six Phase 0 dataset hashes and all three approved manifest file hashes. Existing preprocessing outside the clustering subtree, teammate outputs and model code were preserved. The frozen partitions were used only as authorized. [Test transcript](../../outputs/clustering/phase2/test_results.txt) · [Phase 2 protection checks](../../outputs/clustering/phase2/verification.json)

## Reproduction and Phase 3 review

This package keeps the scored run records, compact profiles, stability tables and plots. Historical per-booking assignments, fitted pipelines and the SQLite registry remain local. Use a disposable checkout with an empty Phase 2 output destination to regenerate the trial archive.

From the repository root, using the project interpreter:

```powershell
.\.venv\Scripts\python.exe -B -m src.clustering.experiments population
.\.venv\Scripts\python.exe -B -m src.clustering.kmeans_batch sweep
.\.venv\Scripts\python.exe -B -m src.clustering.kmeans_batch features
.\.venv\Scripts\python.exe -B -m src.clustering.phase2_followup
.\.venv\Scripts\python.exe -B -m unittest discover -s tests -v
```

The reproduction config is [phase2.json](../../src/clustering/configs/phase2.json). Run-specific parameters, panels, artifact hashes, profile paths and software versions are in `outputs/clustering/phase2/runs/<run_id>/` and `outputs/clustering/experiments/registry.sqlite3`. Detailed fitted artifacts are at `artifacts/clustering/phase2/<run_id>/pipeline.joblib`. The fresh baseline artifact is `pipeline.joblib` generated locally. Primary and secondary reference artifacts and PCA evidence are in `outputs/clustering/phase2/frozen/`. The feature config generator is `src/preprocessing/clustering/phase2_features.py`. Local commit `377e47c` contains the implementation, config and tests. The historical commit is preserved on the original local branch and its implementation is replayed on the dedicated clustering branch.

Phase 3 can focus on K=2–4 and a small set of controls. Test the stability of K=3 with bounded or omitted history, including profiles of matched smaller clusters and collisions under the reduced geometry. Then test selected two-factor combinations involving history treatment and stay or guest representation. Repeat the key comparison on predefined collision-excluded records and report how coverage and profiles change alongside the primary panel. Keep the K=4 baseline and both frozen references as anchors. Consider a higher-K solution only when a smaller segment has a stable profile and a clear operational use. The independent clustering test remains reserved for a later frozen evaluation.
