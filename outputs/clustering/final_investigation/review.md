# Supplementary clustering investigation

The evidence supports retaining the approved four-group K-Means model with ten K-Means++ starts. A two-component tied-covariance GMM at regularization 0.01 is a promising replacement candidate: common-space separation and subset repeatability improve, while density-fit criteria and Calinski–Harabasz favor the approved diagonal model. Both recommendations remain at the review stage. No final model, assignment ledger or Word report was replaced, and nothing was pushed.

Open [the interactive evidence dashboard](index.html) for filters, parameter details, profiles and high-resolution figure downloads. The [implementation walkthrough](../../../docs/clustering/code_walkthrough.html) explains the execution order and an actual synthetic-booking inference example. The [course checklist](../../../docs/clustering/requirements_coverage.md) identifies remaining decisions and submission tasks.

## Controlled comparison and evaluation population

All supplementary models use the existing 44,329 fitting bookings and the same 9,499 validation bookings. Preprocessing and both common reference geometries are fitted on fitting rows only. Silhouette uses the identical 3,000-booking validation panel; DBI and CH use all validation bookings. Validation is reused development evidence, not a new independent test. No historical test bookings are fitted or scored by this supplement.

Configurations A and B have identical estimator settings. A uses the original representation; B uses the selected compact K-Means or timing GMM representation. C uses those selected features with investigated estimator settings. Native metrics remain available but cannot substitute for common-space comparisons across representations.

| Algorithm and configuration | Behaviour SS ↑ | Mixed SS ↑ | Behaviour DBI ↓ | Behaviour CH ↑ |
|---|---:|---:|---:|---:|
| K-Means A: original representation, original settings | 0.05534 | 0.04499 | 3.0402 | 1173.6 |
| K-Means B: selected features, original settings | 0.19891 | 0.10075 | 1.7381 | 1807.5 |
| K-Means C: retain approved settings | 0.19891 | 0.10075 | 1.7381 | 1807.5 |
| K-Means alternative: twenty starts, same weights | 0.19912 | 0.10095 | 1.7382 | 1809.0 |
| GMM A: original representation, original settings | 0.15302 | 0.05734 | 2.2021 | 1163.6 |
| GMM B: timing inputs, original settings | 0.12249 | 0.02825 | 2.1417 | 1227.1 |
| GMM C: approved two-component diagonal model | 0.29698 | 0.13169 | 1.6050 | 2273.4 |
| GMM C: proposed two-component tied model | 0.32357 | 0.14956 | 1.4537 | 2083.2 |

K-Means improvement from A to approved C is attributable to representation; estimator settings remain the same after the additional search. For GMM, feature replacement alone worsens both common Silhouettes; changing estimator settings on those inputs then improves separation. The [complete controlled table](controlled_comparison.csv) contains both common geometries, native metrics, settings, density objectives and runtime provenance.

## Search space and actual work

| Algorithm | Broad stage | Refinement | Held fixed |
|---|---|---|---|
| K-Means | K=2–10 at K-Means++, ten starts | K=2/3/4 × K-Means++/random × 1/10/20 starts | Five selected inputs; Lloyd; max_iter=300; tol=0.0001; seed=42 |
| GMM | Components=1–8 × spherical/diagonal/tied/full at reg=0.005 | reg=0.0001/0.001/0.005/0.01 at (2,diag), (2,full), (2,tied), (8,diag) | Two timing inputs; three kmeans starts; max_iter=200; tol=0.001; seed=42 |

K-Means refinement preserves approved detail while examining two coarser operational resolutions. GMM refinement includes the approved diagonal pair, a full-covariance comparison at the same count, the common-Silhouette leader and the density leader. There is no combined metric score or size cutoff.

The staged grid investigates **24 of 54** declared K-Means parameter combinations and **44 of 128** declared GMM combinations. These counts exclude original-representation A/B controls and weight variants. Untested combinations are explicitly marked in [search coverage](search_coverage.csv); this is not an exhaustive search claim.

There are **77 recorded trial roles representing 76 distinct algorithm/parameter/preprocessing configurations**. K-Means B duplicates the approved configuration numerically, because the control and retained selection have different reporting roles. Fourteen trial roles reuse directly matching earlier evidence; 63 trial roles were newly fitted. All 77 main records converged without captured warnings. Four one-component GMMs are density references with unavailable clustering metrics.

There are **119 actual supplementary fitting executions**: 63 new main-trial fits, nine anchor/profile fits, 42 additional seed/subset fits and five weight-profile refits. Twelve matching approved-model stability records were reused. The [execution ledger](executions.csv) records each actual fit separately. Timings measure estimator fitting, exclude preprocessing and scoring, and have reused/new provenance. Unequal budgets and previously recorded timings preclude a controlled speed ranking.

## K-Means recommendation

Retain **K=4, K-Means++, n_init=10, Lloyd**, with the approved request/weekend weights pending review.

- K=2 gives higher behaviour Silhouette (0.23435), but merges party/service distinctions into two broad timing/stay groups. Its weakest fitting-subset ARI is 0.92645 versus 0.99334 for approved K=4. That is a trade-off, not a failure against an imposed threshold.
- The shortlisted three-group model gives behaviour/mixed SS 0.19425/0.10531, loses the distinct large-party group, and has weakest subset ARI 0.96678. It remains a reasonable coarser alternative rather than a universal winner or loser.
- Counts above four reduce fitting inertia while weakening common-space separation. Lower inertia alone is expected as K grows and cannot justify extra groups.
- Twenty starts improve behaviour SS by only 0.00021 and preserve essentially the same four profiles. One start can reach a worse local optimum. Retaining ten starts after systematic investigation is defensible.

Approved validation groups comprise approximately 28.4% request-bearing ordinary parties, 44.3% zero-request bookings, 11.2% larger parties and 16.1% short-lead stays. These are validation profiles; full-cohort fitted IDs and proportions need not match them numerically. Cluster IDs are local to each fit.

## Limited weight sensitivity

Weights multiply squared-distance contributions because coordinates are multiplied by their square roots. Lead/stay use standardized log1p values; guests use standardized imputed totals; requests use standardized square roots; weekend ratio remains on its natural scale. Weighting does not otherwise change those transforms.

| Requests / weekend weights | Behaviour SS ↑ | Mixed SS ↑ | ARI against approved validation labels |
|---|---:|---:|---:|
| 0.65 / 0.65 — approved | 0.19891 | 0.10075 | 1.00000 |
| 0.50 / 0.65 | 0.15016 | 0.07516 | 0.45449 |
| 1.00 / 0.65 | 0.20333 | 0.10459 | 0.96627 |
| 0.65 / 0.50 | 0.19891 | 0.10075 | 1.00000 |
| 0.65 / 1.00 | 0.19912 | 0.10095 | 0.99957 |

Each initial control keeps the approved four-group, ten-start estimator. Reducing request weight to 0.5 shifts the solution substantially toward stay-length distinctions: the longest-stay group averages 4.59 nights, while the other large group averages 2.15. It no longer retains the approved zero-request boundary. Weekend controls change very little.

Request weight 1 modestly improves common separation and preserves the four broad profiles. With twenty starts it gives behaviour/mixed SS 0.20328/0.10469 and weakest subset ARI 0.99105; this checks the promising estimator/weight interaction without extending the feature search. The larger-party group remains about 11.3%; the short-lead group shrinks to about 14.7%.

Weight 1 is a credible optional alternative. These results do not demonstrate that 0.65 is intrinsically superior. Keeping 0.65 is a continuity/interpretation choice pending review, not a claim of numerical optimality. Inertia is not compared across weights because the objective geometry changes. [Weight profiles](weight_profiles.csv) preserve original-unit means for every one-factor control.

## GMM recommendation and alternatives

Review **two tied-covariance components, reg_covar=0.01, n_init=3, init_params=kmeans** as the proposed segmentation. Retain the approved diagonal model until a decision is made.

| Property | Approved diagonal, reg=0.005 | Proposed tied, reg=0.01 |
|---|---:|---:|
| Behaviour / mixed SS ↑ | 0.29698 / 0.13169 | 0.32357 / 0.14956 |
| Behaviour / mixed DBI ↓ | 1.60495 / 2.69694 | 1.45372 / 2.48755 |
| Behaviour / mixed CH ↑ | 2273.39 / 820.80 | 2083.25 / 734.89 |
| Native timing SS ↑ | 0.42075 | 0.44304 |
| Fitting BIC ↓ | 236471.08 | 237123.06 |
| Validation mean log-likelihood ↑ | −2.64809 | −2.65069 |
| Validation maximum responsibility below 0.8 | 13.84% | 6.85% |
| Near-arrival validation share | 20.03% | 14.20% |
| Near-arrival mean lead days | 7.55 | 4.28 |
| Minimum seed ARI | 1.00000 | 1.00000 |
| Minimum fitting-subset ARI | 0.97486 | 0.98626 |

The proposed model retains a broad advance-booking group and a more concentrated very-short-lead group. Common separation and stability support that segmentation. The trade-off is a smaller near-arrival component, worse CH in both common spaces and worse BIC/likelihood. Lower membership ambiguity is confidence under the fitted mixture, not external evidence of correct labels. Regularization 0.01 is only marginally better than 0.005 within tied covariance; neither setting is uniquely proven optimal by reused validation.

The two-component full-covariance alternative at reg=0.0001 has better BIC (235352.51) and validation likelihood (−2.64321), but weaker behaviour/mixed SS (0.27697/0.12019). The density-leading eight-component diagonal model at reg=0.0001 has BIC −36039.87 and validation likelihood 0.48872, yet common SS 0.00292/−0.02386 and behaviour DBI 5.07918. Profiles largely isolate exact one-, two-, three-, four- and five-night stays and a zero-lead group. Narrow continuous components can fit discrete count peaks well without discovering useful behavioural groups.

For that eight-component model, global ARI remains fairly high but weakest matched Jaccard reaches zero under several perturbations. A component can disappear or radically move while overall agreement remains high. No strict ARI or cluster-share threshold was used to reject it; the recommendation follows the combined scientific interpretation.

## Post-fitting cancellation description

Outcome-blind recommendations were serialized before cancellation labels were loaded. The outcome script reads only cancellation/request fields from the checked raw snapshot and joins them one-to-one to the **approved full-cohort assignments**. It writes aggregate tables only. Its lineage records the candidate-review and assignment fingerprints. No candidate is chosen or revised using these outcomes.

Raw H2 cancellation is **41.73%** (33,102/79,330). The eligible descriptive cohort is **41.79%** (33,079/79,163).

| Approved algorithm / segment | Bookings | Cancellation |
|---|---:|---:|
| K-Means — longer stays with requests | 20,211 | 23.82% |
| K-Means — larger parties | 9,362 | 36.97% |
| K-Means — short-notice short stays | 14,543 | 18.50% |
| K-Means — advance bookings with few requests | 35,047 | 63.10% |
| GMM — advance arrivals | 60,402 | 48.97% |
| GMM — near-arrival bookings | 18,761 | 18.66% |

| Recorded requests | Bookings | Cancellation |
|---|---:|---:|
| 0 | 47,853 | 55.00% |
| 1 | 21,377 | 22.08% |
| 2 | 8,125 | 21.40% |
| 3 | 1,584 | 17.61% |
| 4 | 198 | 10.61% |
| 5 | 26 | 3.85% |

Pearson count/outcome correlation is −0.29425 and Spearman correlation is −0.32474. These summarize association, not a causal service effect. Four/five requests have little support. Special requests represent recorded service requirements; BookingChanges explicitly measures lifecycle amendments. That distinction does not guarantee requests were known at booking creation. Requests can accrue later and cancellation can affect the opportunity to accumulate them. Retain requests by agreement and disclose the unresolved timing caveat.

## Existing temporal robustness evidence

The preserved retrospective review uses only the original fit/validation union (53,828 bookings). Its two arrival-date cutoffs each have ordinary and original-group-purged fitting variants. Historical clustering and supervised test bookings never enter fitting, scoring or cutoff selection. Calendar metadata was read from raw H2 for all rows and then aligned to development IDs; no claim is made that all raw test metadata was unread.

Approved GMM behaviour Silhouette ranges 0.281–0.317 and improves over its baseline across both common Silhouettes, DBIs and CH scores in all four variants. Approved K-Means ranges 0.132–0.192; its baseline has higher behaviour SS in three variants and higher mixed SS in all four. Selected K-Means retains stronger behaviour DBI/CH and recognizable party/service profiles. This does not justify claiming that it is uniformly superior or temporally robust on every criterion.

Original fifteen-input grouping does not prevent reduced-vector matches. Different bookings can collapse to identical five- or two-input values; equality alone is not leaked identity. The previous seen/unseen analysis does not support interpreting 96% GMM reduced-pattern overlap as a 96% leakage rate. Its limited unseen-pattern sample and dependence between patterns restrict that conclusion.

The time basis is scheduled arrival, not an observed booking-creation timestamp. H2 was already explored, so these checks are retrospective development evidence. The new tied candidate has **not** received temporal evaluation. No additional temporal experiments were run. [Existing review](../robustness_review/review.md) and its evidence remain unchanged.

## Implementation, preservation and validation

The supplement reuses the existing estimator factory, feature transformer, fixed reference evaluator, stability alignment and atomic writers. Small separate entry points keep unsupervised search, outcome-blind review, post-fitting outcome inspection and rendering understandable. The cache now rejects reuse if a recorded trial ID is supplied with different settings. Shortlist stability uses descriptive fitting/validation variable names and explicit subset handling.

The frozen scientific core and dashboard builder remain byte-identical. Essential fingerprints, fitting-only preprocessing, frozen partitions and inference checks were retained: removing them for cosmetic simplicity would invalidate provenance. The existing HTML receives only a supplementary navigation link; its embedded data, scripts and approved figures are preserved. Nothing is deleted or archived by this task.

- Python suite: **78 tests, 77 passed, one skipped**. The skip is the pre-existing optional GUI inference check requiring local supervised regression/classification joblibs. No teammate models were rebuilt. [Test log](automated_tests.txt).
- Before/after regression: all four approved pipelines reproduce all 79,163 published labels. Both GMM probability matrices and sampled transformed feature values match the before snapshot within 1e−12; approved parameters and partition hashes match exactly. Approved validation common metrics were also reproduced during anchor fits within 1e−9. [Regression checks](regression_checks.json).
- Dashboard JavaScript: **12 checks passed** against a DOM test double using the actual generated script, covering filters, figures/download paths, one-component N/A values, profiles and stability details. This is not a real-browser layout test. Browser access was unavailable; native binding failed. [Control checks](dashboard_checks.json).
- Protected files, old figures, saved artifacts, Word-file metadata and the navigation-only HTML difference are recorded in the [preservation audit](preservation_audit.json). The Word file was open in Word, so its preservation check uses size/mtime rather than reading its locked contents. The report was not edited or regenerated.

Twelve new figures are supplied in both 300-DPI PNG and vector SVG. Original figures and generating functionality remain intact. The [file inventory](file_changes.csv) distinguishes this task's changes from the pre-existing uncommitted temporal review. Virtual environments, local model joblibs, backup bundle/ZIP and task caches remain ignored.

## Remaining review decisions

Approve or reject tied covariance for GMM, and decide whether the modest request-weight gain merits changing K-Means. No replacement is necessary merely to show that optimization happened. A newly approved model would require a separate full-cohort fit, updated assignments/profiles, application checks and coordinated report edits.

The course brief permits named optimizers or another approved optimizer. This implementation uses transparent staged estimator loops; confirm acceptance if the course expects a specific optimizer API. Final team report integration, final ZIP/submitted commit references and the live demo remain team submission actions. A genuinely untouched post-review assessment requires new data; operational usefulness and field availability at decision time remain unmeasured.
