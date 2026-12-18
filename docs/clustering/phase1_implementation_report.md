# Phase 1 clustering infrastructure and verification

18 December 2026 · H2 City Hotel booking segmentation

## Executive summary

Phase 1 implemented and verified an independent clustering workflow. It reconstructs raw booking IDs for the inherited development cohort, partitions repeated inputs together, fits preprocessing exclusively on authorized fitting records, compares assignments in a common reference space, and records experiment outputs in an append-only registry. All 50 repository tests passed. Small K-Means and GMM runs produced valid assignments and reloadable artifacts. Their scores are infrastructure checks.

The active population is `h2-987be5f609f33094`. It includes **44,329 fitting**, **9,499 validation**, and **9,501 independent clustering test** records. The full fitting partition produces **33 baseline columns**. The provisional common reference has **39 columns**, including eight reserved missing or unseen indicators. The maximum squared distance budget is **0.20 per behavioural group**, while booking behaviour accounts for **42.15%** of the observed mean distance on the sampled validation pairs. Review that imbalance before authorizing the reference for Phase 2 selection.

## 1. How to select clustering features

Use the five criteria as an eligibility screen. First ask what aspect of segmentation a feature represents, when it is measured, how an analyst would interpret it, what existing features it overlaps, and whether its distance has a sensible scale. Availability at booking creation is a separate requirement for a future live assignment interface. The agreed research objective is retrospective and outcome-independent, so the audit evaluates whether a field is defensible at the H2 snapshot and how any amendments could affect its interpretation. Booking changes, deposit type, assigned room type and final outcomes are prohibited. Waiting-list time remains deferred. [Feature eligibility audit](phase0_feature_eligibility.md)

Once a feature passes that screen, determine its contribution experimentally. Compare a representation containing it against a declared ablation or substitute with the same fit and validation rows, model search conditions, and fixed reference. Inspect changes to distance contributions, stability, population shares, and original-unit profiles. A dry-run model that isolates parking or repeat history can be a diagnostic for dominant variables. A higher internal score alone gives insufficient evidence to adopt that representation. For H2, prioritize history and parking ablation, channel substitution for MarketSegment, and original versus engineered stay/party variables.

## 2. Cohort, grouping and row provenance

| Partition | Rows | Share | Input groups | Deviation from target |
| --- | ---: | ---: | ---: | ---: |
| Fitting | 44,329 | 69.9979% | 22,567 | −0.0021 percentage points |
| Validation | 9,499 | 14.9994% | 4,832 | −0.0006 percentage points |
| Independent clustering test | 9,501 | 15.0026% | 4,893 | +0.0026 percentage points |
| Total | 63,329 | 100% | 32,292 | |

The shared training split remains the sole development cohort. The workflow reconstructs its position in the tracked shared-clean CSV and raw H2 using exact, opaque record equality and the existing exclusion ledger. It reapplies only the two known Country corrections to reproduce the shared-clean join and fails if the raw, clean and inherited training order or multiplicities disagree. Equality in this join can include outcome text because it is checking bookkeeping identity. **Clustering groups and selection use eligible sources only.** The supervised test CSV is absent from the loader inputs. Its byte hash was verified separately.

The baseline retains all eligible duplicate records, zero-night bookings and valid extremes. It inherits 167 zero-recorded-guest exclusions and the historical exclusion of raw row 8456 for ADR 5400. The alternative policy interface supports explicit raw-ID exclusions, zero-night filtering and restorations restricted to the historical exclusion ledger. Each produces a new, fingerprinted population. Phase 1 exercised those options only on synthetic fixtures.

Grouping uses the ordered 15 Phase 0 core sources. Trim category values and normalize known missing markers. Canonicalize whole numerics so forms such as `0` and `0.0` are identical. Encode unknown Children as null, distinct from a recorded zero. Hash the canonical row as a JSON array with SHA-256. Then shuffle distinct groups at seed 42 and allocate complete groups through randomized draws weighted by available row capacity. When a group cannot fit within the remaining targets, allocate it to the largest remaining deficit. A structural verification found no group crossing partitions.

The first allocator filled targets by descending group size and gave the largest partition a disproportionate number of large groups. On that version, 82.0% of fitting records and 15.9% of validation records had repeated eligible inputs. The revised allocator reduced those shares to 62.3% and 62.2%. This was a grouping diagnostic, independent of the clustering scores. The original population and early smoke remain traceable. The first smoke was invalidated in the registry and linked to its replacement. These group IDs describe identical eligible inputs and carry no claim of customer identity.

### Manifest specification

- `booking_id` encodes the first 16 hex digits of the raw SHA-256 and a one-based raw record number. The full raw fingerprint and versioned manifest identify the originating snapshot.
- `raw_record_number` and `shared_train_record_number` count CSV data rows excluding the header. The latter is zero for a separately restored historical row.
- `group_id` is the SHA-256 of the 15 normalized source values. `partition` is `fit`, `validation` or `test`, and `eligibility` records inherited membership or restoration.
- `manifest.json` records schema, sources and full byte fingerprints, seed, requested fractions, rule version, group definition, counts and fingerprints of the compressed membership and exclusion tables. The exact CSV source byte hashes are checkout-dependent. A checkout that changes line endings should regenerate its manifest.
- `exclusions.csv` contains affected raw row numbers and reasons. `membership.csv.gz` holds IDs and membership only. The runner loads eligible columns and requested fitting or validation records from the source snapshots. Both smoke assignment files were checked against that manifest and map to the raw record numbers.

The independent clustering test is reserved. Its reported totals and group counts describe the locked manifest. Its observations were not loaded for model fitting, scoring, profiling or design. Phase 0 had already inspected aggregate statistics on the parent shared-training cohort before this split existed. The locked partition is model-unseen and internal to H2. A final authorized evaluation entry point still needs a frozen configuration and is deliberately outside the development loader. [Reproducible population metadata](../../outputs/clustering/final/development_protocol.json) · [Protection and partition verification](../../outputs/clustering/phase1/verification/phase1_verification.json)

## 3. Features, preprocessing and the dimensional discrepancy

| Baseline block | Fitted columns | Treatment |
| --- | ---: | --- |
| MarketSegment | 8 | Full one-hot across observed fitting levels |
| CustomerType | 4 | Full one-hot across observed fitting levels |
| Meal | 4 | Full one-hot across observed fitting levels |
| ReservedRoomType | 7 | Full one-hot across observed fitting levels |
| Other conceptual features listed below | 10 | One column each |
| **Total** | **33** | 23 categorical indicators plus 10 numerical columns |

The ten single-column terms are LeadTime, TotalNights, WeekendRatio, TotalGuests, HasChildren, IsRepeatedGuest, TotalPreviousBookings, HistoricalCancellationRatio, HasParkingRequest and TotalOfSpecialRequests. The observed nominal cardinalities sum to **23**, so an estimate of 34 would require 24 indicators or an added level. There are four observed meal levels in the fitting data. The earlier estimate did not document an extra category. The K-Means smoke used only 1,000 fitting rows and did not observe `MarketSegment=Undefined`, so its native width was **32**. Each fitted artifact keeps its own output schema. [Baseline column manifest](../../outputs/clustering/phase1/verification/baseline_encoded_features.csv) · [Full fitting and category diagnostics](../../outputs/clustering/phase1/reference_audit_fd91c04dd402.json)

The baseline trims nominal values, one-hot encodes every observed level, and applies no automatic rare grouping. An available missing level is represented explicitly. A novel category, or missing value where the field had no fitted missing level, produces an all-zero block under the baseline policies. Its squared distance to a known level is 1, compared with 2 for a mismatch between known one-hot levels. The config also supports separate always-reserved missing/unseen columns, rejecting unknowns, and routing unseen values to a declared rare bucket. Thresholds measure frequency as a fraction of fitting rows. The baseline keeps full one-hot geometry for observed levels. For GMM, a constant dummy can hit the covariance floor, and the sum-to-one relationship of a full observed block induces a centered linear dependency. Use diagnostics, consider dropping constant columns for the fitted model, and compare compact or reduced-rank inputs.

Implemented options include:

- Raw stay, party, parking and prior-booking counts, engineered totals, binary parking and child flags, safe weekend and child ratios, a zero-night flag, a history-presence flag, a raw or smoothed prior-cancellation ratio, and feature ablations. Ratios use a declared zero when their denominator is zero. The smoothed historical ratio applies a half-count on each side when history exists. Require explicit `allow_overlap` for combinations that duplicate source information.
- Eligible categorical substitutions and ablations, including DistributionChannel for MarketSegment, sine/cosine or one-hot arrival month, and compact Portugal/international/missing origin. Raw country is available for profiles. Excluded and deferred fields fail configuration validation.
- Identity, `log1p`, and square-root transforms. Standard, min–max, robust, bounded quantile and unscaled modes. Binary and ratio variables can be left natural or compared under a selected scaler. A fitted zero IQR fails with an actionable error. Constant columns are logged, and configs can retain or drop them. Fitted full-SVD PCA supports dimensions, explained-variance fractions and optional whitening. The code checks numerical rank and records loadings.
- Fit-only parsing and child median before composing totals. Numeric inputs must be nonnegative, whole and finite; repeat must be binary, and month values must be known when cyclical encoding is used. Fit retains a feature manifest with source fields, engineering, transform, scaling, encoding, multiplier, bounds, category policy and constant status. Profiles read normalized original booking attributes, preserve missing Children, and describe observed party totals separately from imputed model features.

## 4. Provisional reference geometry

The complete fitting partition defines this fixed reference. The smoke models fit independent preprocessing on their respective 1,000-row fitting samples. Changes to their input config do not change the reference. The group and conceptual weights below are squared-distance budgets. A scalar feature is multiplied by `sqrt(group weight × feature fraction)`. For full one-hot blocks the multiplier also includes `1/sqrt(2)`, so any two distinct levels have the same unit squared distance before weighting. Missing and unseen levels in those blocks have separate slots under this reference.

| Group | Concepts and within-group shares | Transform and fitted upper bound |
| --- | --- | --- |
| Booking behaviour, 0.20 | LeadTime, MarketSegment and CustomerType, 1/3 each | LeadTime `log1p`, then bounded at fitted transformed p99 = 6.11368 (451 days). Full normalized one-hot for both nominal fields. |
| Stay characteristics, 0.20 | TotalNights and WeekendRatio, 1/2 each | TotalNights `log1p`, then bounded at fitted transformed p99 = 2.30259 (9 nights). WeekendRatio in [0,1]. |
| Guest composition, 0.20 | TotalGuests and HasChildren, 1/2 each | Impute Children first. TotalGuests uses identity and is bounded at fitted p99 = 4. HasChildren is an unscaled indicator before weighting. |
| Historical behaviour, 0.20 | HasRecordedHistory, all of the group | Prior observed canceled plus non-canceled count greater than zero. One flag limits exposure to history’s sparse tail. |
| Service preferences, 0.20 | Meal, ReservedRoomType, HasParkingRequest and TotalOfSpecialRequests, 1/4 each | Full normalized one-hot for Meal and Room. Parking is binary. Special requests use identity and a fitted p99 of 3. |

Bounded fields divide their transformed value by the recorded p99 and clip to [0,1]. The valid lower endpoint is zero. Values above the bound map to 1 in the reference only. An all-zero fitted bound yields zeros and a warning. Raw profiles retain original values. Full one-hot, scalars and flags stay within their declared squared-distance caps even for novel admissible records. Baseline OHE has 23 observed columns. The reference retains 31 nominal slots, including eight constant-on-fit missing and unseen slots, and eight scalar columns.

The diagnostic drew 2,000 validation IDs uniformly without replacement at seed 42, then sampled 10,000 distinct-row pairs independently from that panel at seed 42. Pair draws can repeat.

| Group | Mean squared contribution | Share of total mean | Nonzero pair share |
| --- | ---: | ---: | ---: |
| Booking behaviour | 0.07748 | 42.15% | 99.67% |
| Stay characteristics | 0.02237 | 12.17% | 89.77% |
| Guest composition | 0.01432 | 7.79% | 45.60% |
| Historical behaviour | 0.02558 | 13.92% | 12.79% |
| Service preferences | 0.04405 | 23.97% | 80.40% |

Every observed historical mismatch consumes the 0.20 group cap. This is a consequence of choosing one simple history concept and explains why its conditional influence is large despite sparse mismatches. Booking behaviour’s broad coverage explains much of its larger average. Keep the proposed geometry fixed through review. A scientifically defensible alternative is to lower the booking budget or predeclare a no-history reference sensitivity before ranking candidates, then report both geometries consistently if approved. Avoid inverse-frequency balancing because it would give rare mismatches greater leverage. [Reference feature manifest](../../outputs/clustering/phase1/verification/reference_encoded_features.csv) · [Pairwise diagnostic](../../outputs/clustering/phase1/reference_audit_fd91c04dd402.json)

## 5. Evaluation, profiles and tracking

Both smoke runs use the same 1,000 fitting IDs at seed 731, 600 validation IDs at seed 732 and 400 silhouette-panel IDs at seed 733. Each panel is uniform without replacement in its parent ordering and has an ordered digest, requested and realized row counts, seed and parent population. The runner uses 128 MiB working memory for silhouette computations. Davies–Bouldin and Calinski–Harabasz use all 600 scored records. The silhouette report gives per-cluster counts on the 400-record panel and flags evaluation clusters below 1%. If a cluster is absent on the panel, the global silhouette record is undefined with an explicit reason. Both smoke panels covered all assigned clusters. Later feature searches should agree on larger shared validation panels and coverage requirements before running candidate comparisons.

Each score carries the metric, manifest/partition, fitted-space fingerprint and hash of the exact ordered score records. Incompatible scores are rejected by the comparison helper. K-Means inertia is recorded on fitting rows. GMM AIC/BIC and log-likelihood are tied to the GMM fitting space. Held-out mean and total likelihood are reported separately with the validation population. ARI requires matching ordered IDs. GMM uncertainty includes normalized entropy, top-two margin, maximum responsibility and effective component membership. Diagnostic preprocessing checks reject invalid inputs and model outputs.

Hard and responsibility-weighted summaries contain original-unit numeric means, medians and p10/p90 via a weighted empirical CDF, binary frequencies, category shares, missingness and deviations from the pooled evaluation population. Pooled statistics weight each booking equally. Distinctive characteristics are ranked by absolute prevalence difference with minimum effective support. Plot utilities accept saved size tables or aligned precomputed coordinates and have no modelling or export side effects. No presentation figures were generated.

SQLite uses a `runs` table for immutable configuration and an `events` table for status history. A run begins in `running` and can end in `completed`, `failed` or `interrupted`. An invalidation appends a reason and can link a replacement. Abrupt process exits can leave a `running` event. Use the registry command to record a confirmed interruption. Run configuration captures direct controls, representation, hypothesis, population, panel IDs/hashes, paths, package versions, seeds, base Git snapshot and source file SHA-256. Completed events include scores, cluster shares, warnings, timings, convergence, output paths and artifact checks. Failed events preserve exception details and paths. Each run uses a new directory. Generated outputs retain the invalidated first run and trial repetitions without redefining their results.

## 6. Executed checks and smoke results

The full unittest suite passed **50 tests**, including 16 new Phase 1 tests, using Python 3.13.13. The final suite took **17.625 seconds**. Fixtures verified partition and ID integrity, non-access to protected supervised data, alternate manifest versioning, holdout access rejection, leakage barriers, fit-only state, engineering, rare and unseen cases, invalid values, serialization, metric formulas, profiles, registry transitions and reproducibility. The real-data smoke verification independently confirmed that assignments join to the exact raw and inherited row numbers. The final protection check matched the six raw/shared/supervised dataset fingerprints recorded in Phase 0 and found no changes to tracked teammate files. [Executed test transcript](../../outputs/clustering/phase1/verification/test_results.txt) · [Verification record](../../outputs/clustering/phase1/verification/phase1_verification.json)

| Smoke result | K-Means | GMM |
| --- | ---: | ---: |
| Native feature dimensions | 32 | 5 |
| Fitting / validation / silhouette rows | 1,000 / 600 / 400 | 1,000 / 600 / 400 |
| Native silhouette | 0.1863 | 0.1439 |
| Common reference silhouette | 0.1219 | 0.0081 |
| Native Davies–Bouldin | 1.6017 | 2.0867 |
| Common reference Davies–Bouldin | 2.4147 | 4.7018 |
| Native Calinski–Harabasz | 118.56 | 75.93 |
| Common reference Calinski–Harabasz | 75.25 | 14.76 |
| Validation cluster sizes, native label order | 102, 287, 166, 45 | 50, 192, 314, 44 |
| Fit wall time including preprocessing | 0.20 s | 0.11 s |
| Iterations and status | 7, below iteration cap | 24, converged |
| Smallest validation cluster | 7.50% | 7.33% |

K-Means used explicit K=4, k-means++ initialization, three restarts and seed 42. The GMM smoke used four diagonal components, regularization 0.001, two starts and seed 42 on a compact numerical representation. Its mean maximum responsibility was 0.8433, 39.5% of validation bookings had maximum responsibility below 0.8, and the largest export-rounding error in the sum of a probability row was approximately `9.61e-13`. Its minimum variance reached the configured regularization floor. The fitted pipelines reproduced all saved predictions after serialization, and the reloaded GMM reproduced posterior probabilities. Both final runs had no recorded warnings. These run sizes and representations were chosen to verify the infrastructure. They do not provide a baseline or a final algorithm ranking. [K-Means smoke](../../outputs/clustering/phase1/runs/42d4cc3855e6430e8c18aa77d34fb736/evaluation.json) · [GMM smoke](../../outputs/clustering/phase1/runs/4fe568f4da7b447695099181d27620e4/evaluation.json)

## 7. File inventory and integration

All additions are inside existing repository parents. Existing project files remained unchanged. The 11 implementation, configuration and test files are in local commit `b3a0e0d`. The reports and generated evidence are available in the working directory. The smoke registry records the base Git revision and exact implementation file hashes from execution, before the implementation commit.

| Directory | New implementation files |
| --- | --- |
| `src/preprocessing/clustering/` | `feature_contract.py`, `population.py`, `transformers.py` |
| `src/clustering/` | `evaluation.py`, `experiments.py`, `profiles.py`, `registry.py`, `visualizations.py` |
| `src/clustering/configs/` | `phase1.json` |
| `tests/` | `test_clustering_preprocessing.py`, `test_clustering_experiments.py` |
| `docs/clustering/` | `phase1_implementation_report.md`, `phase1_decision_log.md` |

Generated evidence is stored at:

- `data/preprocessed/clustering/h2-987be5f609f33094/` and historical `data/preprocessed/clustering/h2-0d21bdeadd2bc61e/`, each containing `manifest.json`, `membership.csv.gz` and `exclusions.csv`.
- `outputs/clustering/experiments/registry.sqlite3` for run records and events.
- `outputs/clustering/phase1/` for `reference_audit_fd91c04dd402.json` and the prior reference audit. `verification/` contains both encoded-feature CSVs, `phase1_verification.json` and `test_results.txt`.
- `outputs/clustering/phase1/runs/<run_id>/` for each logged trial. Each completed run contains `configuration.json`, `panels.json`, `evaluation.json`, `assignments.csv`, `profiles.csv`, `distinctive_characteristics.csv`, `feature_manifest.json` and `categorical_diagnostics.json`. The GMM additionally saves `membership_probabilities.csv`. The final verified run IDs are `42d4cc3855e6430e8c18aa77d34fb736` and `4fe568f4da7b447695099181d27620e4`. Earlier IDs and their status history are in the registry.
- `artifacts/clustering/<run_id>/pipeline.joblib` contains the corresponding local fitted preprocessing and model. The repository already ignores these generated joblib files. The run ledger records their hashes and validation checks.

This package keeps the metrics, configurations, diagnostic tables and test transcript. The population manifest, SQLite registry, fitted models and historical booking-level exports are generated locally.

Run from the repository root to recreate Phase 1 research outputs.

```powershell
.\.venv\Scripts\python.exe -B -m src.clustering.experiments population
.\.venv\Scripts\python.exe -B -m src.clustering.experiments audit
.\.venv\Scripts\python.exe -B -m src.clustering.experiments smoke
.\.venv\Scripts\python.exe -B -m src.clustering.experiments registry --run-id 42d4cc3855e6430e8c18aa77d34fb736
.\.venv\Scripts\python.exe -B -m unittest discover -s tests -v
```

`population` builds or validates an existing version. `audit` generates the proposed reference and full-fitting feature evidence. `smoke` creates new immutable runs. `--population` selects a versioned manifest directory. Follow the run config and panel files for deterministic reproduction. Timing is machine-dependent and run IDs differ. Larger model search phases can call `run_experiment` with validated configurations. Saved pipelines use ordinary booking source columns and expose predictions and GMM probabilities. The final GUI contract and any agglomerative out-of-sample assignment rule are pending team coordination.

## 8. Cleanup and Phase 2 review

The old `src/clustering/run_milestone1_baseline.py`, `tests/test_clustering.py`, guide and legacy outputs are retained while root README links and historical consumers remain active. The old `src/preprocessing/clustering/preprocessing.py` also has a teammate dependency on the provisional hierarchical branch. Approve and coordinate its retirement after the teammate replaces that dependency. The new modules reuse the shared child parser and median imputer without modifying them. The new paths are ready for Phase 2 even while the historical entry points remain available. [Updated decision log](phase1_decision_log.md)

After review, run a fresh full-fitting K-Means reference baseline at K=4 and report native/reference metrics on a shared validation panel. Conduct a staged K=2–10 search and high-value ablations on 10k–20k manifest fitting rows, then rerun shortlisted settings on the entire fitting partition. Prioritize influence of the history and parking groups, the lead-time transform and scale, the stay and guest engineering alternatives, and market/channel redundancy. Check seed and sample stability with ARI, minority cluster agreement and original-unit profiles. Keep the independent clustering test sealed through selection. Reserve extensive GMM tuning for its planned phase.

Before Phase 2, review the provisional reference weights and the optional no-history sensitivity, the baseline all-zero policy for unseen categories, and the shortlist validation panel sizes. Exact grouping uses the full eligible input key. A feature ablation can make records from separate keys identical in that reduced representation, so report those collisions for shortlisted models. Review the compatibility and eventual cleanup with the hierarchical/GUI owner before changing any shared entry point. The deferred timing variables and candidate eligibility changes remain separate future decisions.
