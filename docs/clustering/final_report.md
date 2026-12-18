# CSE382 City Hotel booking segmentation

## Results

The selected models are **eight-cluster K-Means** on bounded mixed booking inputs and a **three-component tied-covariance GMM** on nine principal components. Both improved Silhouette and Davies–Bouldin on the same 9,501-booking independent test cohort under both comparison geometries. K-Means gives more detail for channel, room, meal and family-oriented planning. GMM provides three broader booking groups and reports ambiguous assignments through membership probabilities.

The optimized K-Means reached **0.279 Silhouette and 1.440 Davies–Bouldin** on the no-history reference. Optimized GMM reached **0.203 and 2.264**. The strongest K-Means groups often align with recorded category levels. Recombining independent blocks of booking fields retained mean Silhouette **0.207** for that configuration. The GMM control dropped from **0.198** observed validation Silhouette to **0.049**. The evidence supports reproducible operational segments with an appreciable encoding effect and overlapping booking patterns. It does not establish unique natural customer types.

- [Offline results dashboard](../../outputs/clustering/final/index.html)
- [Final comparison CSV](../../outputs/clustering/final/final_comparison.csv), [all development runs](../../outputs/clustering/final/search.csv) and [freeze record](../../outputs/clustering/final/freeze.json)
- [Application and hierarchical integration handoff](final_integration.md)

## Population and protection

H2 contains 79,330 City Hotel bookings and 31 original variables. The inherited cleaned-and-shared-training cohort contains 63,329 bookings. It carries forward the historical exclusions of 167 zero-guest rows and one extreme ADR record, plus the project's reserved supervised split. The clustering policy retained all eligible bookings, including duplicate bookings, zero nights and valid extremes. No further filters were applied to improve scores. [Historical data characterization](phase0_repository_methodology_audit.md) · [Population protocol and hashes](../../outputs/clustering/final/development_protocol.json)

| Partition | Bookings | Distinct normalized core-input groups | Use |
|---|---:|---:|---|
| Fit | 44,329 | 22,567 | Learn preprocessing and model parameters |
| Validation | 9,499 | 4,832 | Compare representations, tune parameters and check stability |
| Independent clustering test | 9,501 | 4,893 | Evaluate the frozen baselines and optimized models |

The inherited split used cancellation stratification before clustering work began. The clustering split grouped identical normalized core inputs and allocated whole groups using seed 42. It found zero group overlap. Identical core values are a structural grouping key and do not identify a person or a household. Phase 0 inspected aggregate parent-cohort summaries before the clustering test partition existed. The final holdout is internal to H2 and model-unseen. It cannot establish transfer to future seasons or another hotel.

The original population folder was unreadable in this execution environment. The existing builder regenerated the approved lineage in `data/preprocessed/clustering/final-reproduction/h2-987be5f609f33094/`. Its version, byte hashes for `manifest.json`, `membership.csv.gz` and `exclusions.csv`, and row counts matched Phase 2. That regeneration used normalized features only for structural grouping and verification. The modeling workflow requested only fit and validation records until the freeze was published. [Phase 2 population hashes](../../outputs/clustering/phase2/verification.json) · [Final protection audit](../../outputs/clustering/final/evaluation_audit.json)

## Leakage audit and feature rationale

The analysis point is the **retrospective recorded booking snapshot**. The data authors used booking-change log values around the day before scheduled arrival where possible. Several fields have field-specific sources and could reflect amendments, so the application expects snapshot-equivalent input. A real-time model at booking creation would require time-stamped inputs and a separate study. [H2 source definitions and extraction, Table 1 and §2](https://repositorio.iscte-iul.pt/server/api/core/bitstreams/88f580a0-b8a6-4e35-9910-cba3968e3351/content)

| Feature family | Sources and encoded attributes | Reason and treatment |
|---|---|---|
| Booking | `LeadTime`, `MarketSegment`, `CustomerType` | Booking horizon, acquisition and reservation arrangement. Log lead time to damp the upper tail. Encode market and customer type nominally. It was unnecessary to include both market and channel. Fit-only Cramér's V was 0.767. |
| Stay | `StaysInWeekNights`, `StaysInWeekendNights` | Total nights and weekend share describe length and weekend pattern. Use `log1p` on total, preserve weekend share and use zero share when total is zero. |
| Guests | `Adults`, `Children`, `Babies` | Party total and child or infant presence capture group size and family-service needs. Impute `Children` before computing these attributes using the fitting median of 0. Preserve missingness in the original-unit profiles. |
| Service | `Meal`, `ReservedRoomType`, `RequiredCarParkingSpaces`, `TotalOfSpecialRequests` | Encode meal and reserved room as nominal codes. Use a parking request flag and a count of requests. These describe recorded service demand. Room codes are anonymous. |
| Historical activity | `IsRepeatedGuest`, `PreviousCancellations`, `PreviousBookingsNotCanceled` | The mixed K-Means baseline uses repeat status, log prior total and historical cancellation share. These proxies describe recorded prior events, with zero when the ratio is undefined. Both optimized models omit them. The primary reference retains one prior-history flag for sensitivity. |
| Additional diagnostics | `DistributionChannel`, `ArrivalDateMonth`, `Country` | Phase 2 tested channel substitution. Final K-Means tested a cyclic month contrast. Profile normalized origin without fitting on high-cardinality country values. |

The access layer returns eligible source columns only. The feature contract rejects current outcomes `IsCanceled`, `ReservationStatus` and `ReservationStatusDate`, the regression target `ADR`, and derived features based on those fields. It also excludes lifecycle-sensitive `AssignedRoomType`, `BookingChanges`, `DepositType` and `DaysInWaitingList`, identifier-like `Agent` and `Company`, and direct date-period keys. The legacy raw-to-clean lineage check treats complete rows as opaque record identities. It uses neither outcomes nor price as clustering inputs or tuning targets. The supervised test CSV was byte-hashed for integrity without parsing its bookings. [Full 31-field screen](phase0_feature_eligibility.md) · [Model input manifests](../../outputs/clustering/final/features/)

Fit rows supply learned medians, one-hot levels, scaling parameters, caps, constant-column rules, PCA components and model parameters. The algorithms ignore reserved targets even when a supplied app CSV has additional columns. The test entry point verifies the saved freeze, source hashes, fitted artifact hashes and evaluation source before loading test features. The same four verified pipelines evaluated both validation and test. Test results were used for reporting and profiling after selection.

## What changed after Phases 0–2

Phase 0 established the leakage boundaries and identified sparse features capable of dominating Euclidean distance. Phase 1 delivered grouped splitting, train-only preprocessing, reference-space metrics and a small GMM smoke. Phase 2 exposed a K-Means history-defined cluster and demonstrated why native-space metric comparisons can mislead. Its four-cluster mixed baseline was retained as a matched anchor. The earlier eight-numeric-feature Milestone 1 fit used a different population and geometry. Its in-sample score is historical context. [Phase 0 audit](phase0_repository_methodology_audit.md) · [Phase 1 infrastructure](phase1_implementation_report.md) · [Phase 2 findings](phase2_kmeans_report.md)

Final protocol `h2-clustering-final-v1` preserved both independently fit reference definitions from Phase 2 and reevaluated the mixed baseline. Each reference starts from bounded fitted numeric values and normalized full one-hot blocks. The primary allocates equal maximum squared-distance budgets to booking, stay, guests, history and service. The no-history reference reassigns the budget equally across the other four. Typical observed distances are unequal even after equal maximum budgets. Booking accounts for 41.7% of mean primary squared distance and 48.5% without history. The largest observed native mixed history contribution was 189.2 squared-distance units, while its mean contribution was 15.2%. This explains how rare history extremes could dominate a subset of pair distances while making a modest average contribution. [Distance diagnostics](../../outputs/clustering/final/diagnostics/geometry.json)

Scores use Euclidean coordinates and hard assignments. Silhouette uses a uniform, seed-42 panel of 3,000 ordered IDs per partition. Davies–Bouldin and Calinski–Harabasz use all rows. Larger Silhouette and Calinski–Harabasz and smaller Davies–Bouldin indicate improvement under the chosen geometry. The first two common PCA axes represent 22.09% and 13.77% of fitting variation and are used for visualization. Native metrics, likelihood, AIC, BIC and inertia should be compared only within compatible representations and row populations. The optimized K-Means fit geometry equals the no-history reference geometry, so its no-history score partly reflects alignment with its fitting distance. The primary and permutation results qualify that advantage.

The development control shuffles separate booking blocks within fit and within validation while retaining marginal distributions and dependencies inside each block such as weekday/weekend counts and party composition. Refits use three seeds. This is a sensitivity to cross-block structure, rather than a formal statistical test or a ground-truth benchmark. [Permutation scores](../../outputs/clustering/final/diagnostics/permutation.csv) · [EDA, ablations and residuals in the dashboard](../../outputs/clustering/final/index.html#data)

| Validation configuration | Observed no-history Silhouette | Mean block-permuted Silhouette | Interpretation |
|---|---:|---:|---|
| Mixed K-Means, 4 | 0.018 | 0.011 | History-related separation transfers poorly to a geometry without history |
| Bounded K-Means, 4 | 0.232 | 0.204 | Broad separation persists under independent block recombination |
| Bounded K-Means, 8 | 0.279 | 0.207 | Observed associations add separation over a substantial categorical floor |
| Unreduced tied GMM, 4 | 0.224 | 0.048 | More separation depends on cross-block associations, even as one component is unstable |
| PCA tied GMM, 3 | 0.198 | 0.049 | Reproducible mixture assignments capture cross-block booking associations |

The two-component spherical bounded control collapsed to one occupied component on all three permutations. Its internal metrics were undefined. This complements the seed and subsample instability described below.

## Search and selection journal

The development ledger contains **185 scored configurations** at full fitting size, including a one-cluster inertia-only control, and **144 stability refits** across 18 anchors. All 185 estimator fits reached their recorded convergence criteria. Poor separation, tiny groups and poor stability are retained in the ledger. Timings record wall-clock model fitting on this Windows machine with two native threads. Concurrent work and run-to-run variation affect absolute timings. Preprocessing times are recorded separately and shared within a representation during search. [Search ledger](../../outputs/clustering/final/search.csv) · [Per-run metrics and warnings](../../outputs/clustering/final/runs/) · [Stability evidence](../../outputs/clustering/final/stability/)

| Experiment | Settings | Decision and evidence |
|---|---|---|
| Mixed K-Means anchor | Lloyd, K=4, k-means++, 10 starts, `max_iter=300`, `tol=1e-4`, seed 42. Counts 1–8 plus historical Phase 2 1–10. | Reproduced the Phase 2 baseline. A pure recorded-history cluster covers 6.2% of validation. Mixed-space inertia has a diminishing drop around K=4–5 without a unique elbow. |
| Representation and cluster count | Mixed, history omitted, bounded history, bounded no history, bounded with cyclic month, and PCA retaining ≥90% of variance. Counts 2–8, raw lead-time K=4 control, and bounded continuation through K=12. | History omission alone improved some no-history runs. Bounded transformations yielded broader gains under both references. Bounded K=8 improved on K=4 at 0.279 vs 0.232 no-history Silhouette. Seasonal K=8 had similar geometry scores and a group-subset Jaccard minimum of 0.008. |
| K-Means solver and starts | Compare Lloyd/Elkan, k-means++/random, 5/10/25 starts on targeted runs. | Elkan and Lloyd gave the same bounded K=8 metrics. Twenty-five starts gained 0.001 no-history Silhouette and took longer. Random initialization reached a different K=8 partition with higher Silhouette and higher primary DBI. Use 10 k-means++ starts with measured seed and sampling robustness. |
| GMM anchor | Five numerical inputs, four components, diagonal covariance, 2 k-means starts, `reg_covar=0.001`, `max_iter=200`, `tol=0.001`. | Numeric-only baseline finds separate request-count bands and a one-night cluster. Native validation Silhouette is 0.189, while common primary and no-history are 0.024 and 0.047. |
| GMM grid | Numeric, unbounded mixed no-history, bounded mixed and no-history PCA inputs. Components 2–6, `diag`, `tied`, `full` and `spherical` covariance, two k-means starts and covariance floor 0.02. | Bounded spherical K=2 looked strongest on both common metrics but collapsed or changed across stability runs. Unreduced tied K=4 achieved higher shared Silhouette than the eventual selection but had an almost unmatched component on some refits. |
| GMM refinement | For each representation's geometric and eligible BIC anchors, compare `reg_covar` 0.005, 0.05 and 0.15, plus 0.02 with `k-means++` initialization, all with four starts. | The selected PCA tied K=3 retains nine components explaining 92.12% of the input variation. The 0.005 floor improved fit BIC from 717,753 to 693,674 and validation mean log-likelihood from −8.094 to −7.832 within that representation. Its common geometry changed little and its smallest matched group became more repeatable. |

The screen required convergence, every cluster occupied and at least 3% of validation bookings per cluster for deployment candidates. The geometric sort used the smaller of the two common Silhouettes and then the larger of the two Davies–Bouldin values, favouring the smaller such DBI. It guided follow-up experiments rather than dictating the deployment decision. The final choices also used the weakest matched membership, profile utility, scale sensitivity, runtime, and for GMM, likelihood and AIC/BIC within comparable inputs. Higher counts were kept as evidence. The final K-Means choice trades a small amount of separation for more reliably matched clusters than K=9–12 and more useful detail than the stable K=3. The GMM choice trades the strongest geometric or likelihood-only score for repeatable assignments at a useful three-group scale. Full-covariance six-component PCA can fit higher likelihood while yielding a more detailed and less compact shared-space partition.

| Development anchor | Mean seed ARI | Mean whole-group ARI | Lowest whole-group cluster Jaccard |
|---|---:|---:|---:|
| Mixed K-Means baseline | 0.997 | 0.991 | 0.982 |
| Bounded K-Means, 8 | 0.991 | 0.982 | 0.946 |
| Bounded K-Means, 9 | 0.979 | 0.966 | 0.425 |
| Bounded K-Means, 11 | 0.935 | 0.869 | 0.007 |
| Numeric diagonal GMM baseline | 0.770 | 0.592 | 0.000 |
| Bounded spherical GMM, 2 | −0.054 | −0.054 | 0.000 |
| Unreduced tied GMM, 4 (0.02) | 0.830 | 0.968 | 0.003 |
| PCA tied GMM, 3 (0.005) | 1.000 | 0.997 | 0.969 |

Each anchor had four seed refits and four new fits on seeded 80% subsets of whole fitting groups. Refit preprocessing inside each subset. The ARIs compare each replicate with the original on all validation bookings. Jaccard matches clusters by maximum total overlap and exposes brittle minority components even when overall ARI is high. The test ARI between the two optimized model families was 0.282. Their different counts and input choices lead to different segmentation interpretations. [Robustness figure](../../outputs/clustering/final/figures/stability.png)

## Frozen baseline versus optimized results

| Partition | Model | Primary Silhouette | Primary DBI | No-history Silhouette | No-history DBI | Estimator fit (s) |
|---|---|---:|---:|---:|---:|---:|
| Validation | K-Means baseline | 0.120 | 2.483 | 0.018 | 3.676 | 0.289 |
| Validation | K-Means optimized | 0.244 | 1.672 | 0.279 | 1.475 | 0.388 |
| Validation | GMM baseline | 0.024 | 4.200 | 0.047 | 4.116 | 0.717 |
| Validation | GMM optimized | 0.186 | 2.553 | 0.198 | 2.337 | 1.240 |
| Test | K-Means baseline | 0.113 | 2.579 | 0.030 | 4.849 | 0.289 |
| Test | K-Means optimized | 0.236 | 1.642 | 0.279 | 1.440 | 0.388 |
| Test | GMM baseline | 0.010 | 4.358 | 0.035 | 4.271 | 0.717 |
| Test | GMM optimized | 0.193 | 2.540 | 0.203 | 2.264 | 1.240 |

Optimized K-Means stopped after 10 iterations. It uses fitted 99th-percentile bounds, fixed per-group weighting, known-level one-hot encoding with reserved missing and unseen levels, and square-root weighting of squared distances. Optimized GMM uses the unbounded no-history base, with log-plus-standardized lead time and nights, standardized party and requests, natural-scale flags/ratios, and observed-level full one-hot blocks. Its PCA drops constants before selecting variance and keeps nine unwhitened components. The tied covariance simplifies the fit and permits correlated PCA coordinates within components. The GMM stopped after 15 iterations. Its training AIC/BIC were 693,030 / 693,674. Mean validation and test log-likelihood were −7.832 and −7.829 in that fitted PCA geometry. Those likelihood values cannot be directly compared with the five-dimensional numeric baseline.

The GMM test mean maximum responsibility was 0.982, mean normalized entropy 0.042, and 3.56% had maximum responsibility below 0.8. These are model probabilities under the fitted mixture. The online-agent component was especially crisp, consistent with a discrete market label in the inputs. High confidence alone does not establish natural customer groups. [GMM membership distributions](../../outputs/clustering/final/figures/test_gmm_optimized_membership.png)

Despite the disjoint core grouping, exact encoded aliases remain when variables are omitted or inputs are clipped. Optimized K-Means had 437 test aliases (4.6%) and optimized GMM had 323 (3.4%). Removing those records for sensitivity only gave test no-history Silhouette 0.285 and 0.207 on separately drawn 3,000-row panels. The five-input GMM baseline had 5,620 aliases (59.2%). Its sensitivity score rose from 0.035 to 0.072, while remaining below the optimized model. The reported primary scores retain full cohort coverage. The sensitivity figures combine changed membership with fresh panel draws and should be read with that qualification. [Detailed validation outputs](../../outputs/clustering/final/validation/) · [Detailed test outputs](../../outputs/clustering/final/test/)

## Booking segments on the independent test

Profiles below are hard-group original-unit means, computed on all test bookings. The individual CSVs include medians, quantiles, missingness and category rates, plus soft profiles for GMM. Names summarize the fitted assignments and can be used in the team app. The results support inventory and staffing hypotheses. Campaign effectiveness and business effects would require separate evaluation.

| K-Means ID | Share | Lead days | Nights | Guests | Requests | Description |
|---:|---:|---:|---:|---:|---:|---|
| 0 | 17.7% | 83.0 | 3.33 | 1.82 | 0.87 | Online travel-agent bookings, mostly breakfast and room A |
| 1 | 12.0% | 149.8 | 3.01 | 1.83 | 0.14 | Offline agents and tour operators with few requests |
| 2 | 19.1% | 157.5 | 2.75 | 1.76 | 0.28 | Transient-party bookings across agencies and group channels |
| 3 | 10.0% | 234.8 | 2.43 | 1.85 | 0.01 | Group-market bookings with the longest planning horizon |
| 4 | 13.1% | 89.6 | 3.59 | 2.30 | 0.91 | Mostly online bookings with a strong reserved-room-D concentration |
| 5 | 8.6% | 34.4 | 2.48 | 1.61 | 0.54 | Shorter-lead direct and corporate bookings |
| 6 | 12.5% | 72.7 | 2.94 | 1.90 | 0.79 | Mostly online bookings with no meal package |
| 7 | 6.9% | 83.5 | 3.37 | 3.28 | 1.02 | Larger parties with children or infants |

| GMM ID | Share | Lead days | Nights | Guests | Requests | Description |
|---:|---:|---:|---:|---:|---:|---|
| 0 | 42.3% | 173.8 | 2.84 | 1.85 | 0.20 | Advance group and offline-agent bookings, low requests |
| 1 | 49.8% | 84.1 | 3.30 | 2.12 | 0.88 | Online-agent bookings with the longest stays and more requests |
| 2 | 7.9% | 5.7 | 1.98 | 1.59 | 0.50 | Near-arrival bookings, with direct and corporate representation |

K-Means can inform more specific meal, room and service-demand views. Its greater granularity yields recognizable categories, although the categorical alignment limits claims about discovery beyond known fields. GMM gives a compact operational view of advance, online and near-arrival patterns. Its strongest practical distinction is a near-arrival segment that includes more than one market category. Cross-hotel generalization, customer-level linkage, and prospective effects are outside the evidence. [K-Means profile table](../../outputs/clustering/final/test/kmeans_optimized/profiles.csv) · [GMM profile table](../../outputs/clustering/final/test/gmm_optimized/profiles.csv)

## Course requirement checklist

The following maps the clustering contribution to the supplied *CSE382 Project Description and Milestones*. The paper above supplies source definitions. The assignment PDF supplies academic requirements.

| Course sections | Requirement for the clustering contribution | Evidence or handoff |
|---|---|---|
| §§2–6, 21 | H2-only inputs, original field mapping, EDA, missingness, duplicate handling, skew, abnormal values, pipeline and a reproducible split | [Phase 0 field audit](phase0_feature_eligibility.md), [final input manifests](../../outputs/clustering/final/features/), [final EDA](../../outputs/clustering/final/diagnostics/) and [population protocol](../../outputs/clustering/final/development_protocol.json) |
| §§5, 10–12, 19 | Untuned and optimized K-Means/GMM. Justify categorical handling, scaling, cluster counts and tuning criteria. Compare required internal metrics and times on compatible populations. | Both algorithms completed. [Search CSV](../../outputs/clustering/final/search.csv), [final comparison](../../outputs/clustering/final/final_comparison.csv), [freeze](../../outputs/clustering/final/freeze.json) |
| §§10–12, 18–20 | At least three clustering algorithms and a practical hierarchical dendrogram | Team dependency. The hierarchical baseline, optimized version and dendrogram are owned by the teammate. Her new results can use the [shared validation scorer and handoff](final_integration.md). |
| §§9–10, 18 | 2-D visualization, variance reporting and booking-level interpretation | [K-Means test plots](../../outputs/clustering/final/figures/test_kmeans_optimized.png), [GMM test plots](../../outputs/clustering/final/figures/test_gmm_optimized.png), 35.86% common projection and 92.12% fitted GMM PCA retained variance. Supervised PCA/LDA comparisons are team-owned. |
| §§5, 13, 17–18 | Run or view clustering analysis, inspect tuning and comparisons, use saved artifacts locally | [Offline dashboard](../../outputs/clustering/final/index.html), `src.clustering.final_cli`, `artifacts/clustering/final/`, and [GUI handoff](final_integration.md). Joint team app integration and live demo remain team steps. |
| §§16, 21 | Explain direct and indirect leakage and separate development from final evaluation | Leakage Audit above and [machine-readable evaluation audit](../../outputs/clustering/final/evaluation_audit.json) |
| §§17–18 | Reproduction, dependencies, evaluation tables/figures, report, ZIP and GitHub history | [README](../../README.md), [requirements](../../requirements.txt), this report, and the commands below. The team owns final ZIP, submitted SHA and live assessment. Include the clustering files with the team submission and generate local artifacts separately. |

## Open, verify and reproduce

Open `outputs/clustering/final/index.html` directly in a browser. Its figures, search and model switcher work offline. The dashboard links to the pure CSV evidence. The layout adds a new final-study subtree and preserves the Milestone 1 and Phase 0–2 paths because existing commands, tests and the teammate's prior code refer to them. Earlier work remains traceable in its original reports and experiment records.

Run from a Git checkout using [the Python environment setup](../../README.md#setup). The final study used Python 3.13.13, NumPy 2.4.6, pandas 3.0.3, scikit-learn 1.9.1 and joblib 1.6.0. The project requirements cover report generation. Build the course ZIP from the checked-out files so the line endings set in `.gitattributes` survive packaging and the frozen byte fingerprints match.

```powershell
python -m src.clustering.final_restore
python -m src.clustering.final_cli results --partition test
python -m src.clustering.final_cli assign --algorithm kmeans --input outputs/clustering/final/demo_bookings.csv
python -m src.clustering.final_cli assign --algorithm gmm --input outputs/clustering/final/demo_bookings.csv
python -m unittest discover -s tests -v
```

`freeze` checks the original local artifacts and the versioned search and stability JSONs. After unpacking a submission ZIP with serialized models excluded, use `python -m src.clustering.final_restore` before running the application. It refits the frozen configurations and validates all 9,499 assignments, GMM responsibilities, common metrics and PCA panel coordinates against the archived development evidence. It stores the verified copies in `artifacts/clustering/final/reproduced/` with their own hashes because Python set iteration can change the bytes of a semantically identical fitted encoder. The CLI loads these copies when the original artifacts are absent. Run `python -m src.clustering.final_evaluation evaluate` with the original artifacts to reproduce the **existing frozen** holdout analysis. Use the fresh-study procedure below for an independent re-execution of the holdout with newly serialized artifacts. Run `python -m src.clustering.final_report` to regenerate the HTML and figures from saved results.

To redo the full development study in a fresh copy without prior final-study outputs, run the search and refinement first, then the bounded K-Means boundary check and the validations below. Establish the published selections before running the freeze and final evaluation. The freeze serializes fitted pipelines for both model families, and fit-only primary, no-history and two-dimensional PCA reference artifacts. On another OS or numerical stack working from a fresh copy, keep the resulting freeze separate from the archived experiment because hashes, timings and numerical tolerances can vary. The approved dataset fingerprints assume the original CSV bytes and newline format.

```powershell
python -m src.clustering.final_study search
python -m src.clustering.final_study refine
@'
from threadpoolctl import threadpool_limits
from src.clustering.final_study import Development, configuration
with threadpool_limits(limits=2):
    study = Development()
    for k in range(9, 13):
        study.run(configuration('kmeans', 'bounded', k))
    for k in (3, 4, 6):
        for n in (5, 25):
            study.run(configuration('kmeans', 'bounded', k, starts=n))
    study.export()
'@ | python -B -
python -m src.clustering.final_study stability kmeans-mixed-4-lloyd-10 kmeans-bounded-3-lloyd-10 kmeans-bounded-4-lloyd-10 kmeans-bounded-6-lloyd-10 kmeans-bounded-8-lloyd-10 kmeans-seasonal-8-lloyd-10 gmm-numeric-4-diag-0.001-2 gmm-bounded-2-spherical-0.02-2 gmm-history_none-4-tied-0.02-2 gmm-history_none-5-tied-0.02-2 gmm-pca90-3-tied-0.02-2 kmeans-bounded-9-lloyd-10 kmeans-bounded-10-lloyd-10 kmeans-bounded-11-lloyd-10 kmeans-bounded-12-lloyd-10 gmm-pca90-3-tied-0.005-4 gmm-history_none-4-tied-0.005-4 gmm-bounded-3-spherical-0.005-4
python -m src.clustering.final_diagnostics kmeans-mixed-4-lloyd-10 kmeans-bounded-4-lloyd-10 kmeans-bounded-8-lloyd-10 gmm-bounded-2-spherical-0.02-2 gmm-history_none-4-tied-0.02-2 gmm-pca90-3-tied-0.005-4
python -m src.clustering.final_evaluation freeze
python -m src.clustering.final_evaluation evaluate
python -m src.clustering.final_report
```

| Deliverable | Location |
|---|---|
| Selection, project verification and data protection | `src/clustering/configs/final_selection.json`, `outputs/clustering/final/freeze.json`, `outputs/clustering/final/evaluation_audit.json` |
| Search, metrics, training time and fit-only diagnostics | `outputs/clustering/final/search.csv`, `runs/`, `stability/`, `diagnostics/` |
| Final validation and test metrics and profiles | `outputs/clustering/final/final_comparison.csv`, `validation/<algorithm>_<role>/`, `test/<algorithm>_<role>/` |
| Figures and user interface | `outputs/clustering/final/index.html`, `outputs/clustering/final/figures/`, `src/clustering/final_cli.py` |
| Trained models and sklearn reference transforms | `artifacts/clustering/final/` and `outputs/clustering/final/features/` for the feature manifests |
| Programmatic handoff and browser-independent demo input | [Handoff](final_integration.md), `outputs/clustering/final/demo_bookings.csv` |
| Automated verification | `tests/test_clustering_final.py`, `outputs/clustering/final/test_results.txt`, `outputs/clustering/final/verification.json` |

All 59 repository tests passed, including final holdout gating, exact encoded alias detection, hierarchical ID alignment and permutation invariants. The four model artifacts reproduced validation predictions after load. GMM probabilities also reproduced after load. Both optimized models were exercised via the saved-artifact CLI. Artifact restoration and the validation scorer were verified against archived evidence.
