# Retrospective clustering robustness review

The current GMM remains supported for broad timing segmentation. The four-group K-Means remains interpretable and repeatable, but shows weaker temporal separation and does not consistently beat its baseline. The checks support retaining both for descriptive use with revised evaluation claims, rather than automatically changing the fitted models.

## Scope and safeguards

Only the 53,828 original fitting and validation bookings enter this study. The 9,501 historical clustering test bookings and the supervised test population are excluded from fitting, scoring and cutoff selection. Calendar metadata is read from raw H2 and aligned to development IDs; the supervised test CSV is not parsed. The date basis is scheduled arrival, not an observed booking-creation timestamp. Therefore this assesses transfer to later scheduled arrivals, not a prospective booking-time deployment.

The two cutoff fractions (70% and 80%) and seeds (42, 17, 73) were fixed before observing scores. Four pipeline configurations retain their recorded parameters. Every imputer, scaler, category encoding and scoring reference is fitted on earlier rows only. No model, configuration, published result, report or dashboard is overwritten. All 94 protected source, result and saved-pipeline files retain identical bytes.

This is a retrospective robustness study. H2 has already been explored, and many later-arrival rows were in the original development fit. Fresh evaluation estimators exclude every later evaluation row, so there is no fit/evaluation row overlap within these checks. They are not a new untouched test.

## Historical test provenance

The archived 9,501-booking test scores belong to eight-group bounded K-Means and a three-component, nine-PC tied-covariance GMM, together with their baselines. They are not test scores for the current four-group compact K-Means or two-input, two-component GMM. Refitting later on the full cohort does not invalidate the archived measurements for those earlier configurations.

## Chronological partitions

| Later period begins | Earlier fit | Later evaluation | Fit after original-group purge | Earlier rows removed |
|---|---:|---:|---:|---:|
| 2017-02-15 | 37,636 | 16,192 | 33,580 | 4,056 |
| 2017-04-25 | 43,054 | 10,774 | 39,759 | 3,295 |

The group-purged variant removes all earlier fitting bookings whose original 15-feature group occurs in the later evaluation population. Assertions verify zero original-group overlap. The later evaluation population is unchanged between ordinary and purged variants for each cutoff. Estimator preprocessing and reference transforms are relearned for each variant; therefore changes between variants also reflect changes in fitted scaling/reference bounds. Direct baseline-versus-selected comparisons within a variant share the same evaluation geometry.

## Selected model quality

| Cutoff and fitting rule | Model | Behaviour SS | Behaviour DBI | Mixed SS | Mixed DBI |
|---|---|---:|---:|---:|---:|
| temporal_70 | K-Means | 0.145 | 1.813 | 0.076 | 2.645 |
| temporal_70 | GMM | 0.300 | 1.524 | 0.147 | 2.518 |
| temporal_70_group_purged | K-Means | 0.132 | 1.862 | 0.067 | 2.797 |
| temporal_70_group_purged | GMM | 0.281 | 1.627 | 0.134 | 2.700 |
| temporal_80 | K-Means | 0.192 | 1.693 | 0.093 | 2.530 |
| temporal_80 | GMM | 0.317 | 1.451 | 0.153 | 2.381 |
| temporal_80_group_purged | K-Means | 0.141 | 1.825 | 0.069 | 2.864 |
| temporal_80_group_purged | GMM | 0.296 | 1.549 | 0.142 | 2.556 |

![Temporal comparisons](temporal_quality.png)

GMM's selected configuration improves on its baseline in both reference Silhouettes, both DBIs and both CH scores in all four temporal variants. Its broad near-arrival and advance profiles remain recognizable. Alternative seeds are less identical than on the original validation set: minimum ARI is 0.925, rather than an assertion of perfect seed invariance.

K-Means behaviour Silhouette ranges from 0.132 to 0.192 and mixed Silhouette from 0.067 to 0.093. Its baseline has higher behaviour Silhouette in three of four variants and higher mixed Silhouette in all four. Selected K-Means nevertheless has better behaviour DBI and CH in all four variants, while mixed DBI/CH comparisons are mixed. Baseline groups can be small (about 1.4–1.7% minimum share); selected K-Means retains substantial groups (about 12.4–15.2% minimum share). These trade-offs prevent a claim of universal baseline superiority or universal optimization gains.

Seed repeatability remains strong for selected K-Means (minimum ARI 0.993). Later-arrival profiles retain larger parties (mean about 3.22 guests), short-notice short stays (median 7–9 lead days and one night), and request/stay differences. The exact request-rich and few-request boundaries move under stricter fitting populations. Reproducibility under seeds is not evidence of temporal validity by itself.

## Repeated reduced input patterns

![Seen and unseen patterns](seen_unseen_patterns.png)

The labels above bars are panel counts. Conditional means are computed from each row's Silhouette against the same full 3,000-booking panel, rather than recomputing separate clustering tasks after deleting seen rows. No confidence intervals or causal effect of overlap is claimed.

On original validation, K-Means panel Silhouette is 0.221 for seen patterns and 0.169 for unseen patterns (1,740 and 1,260 panel bookings). GMM is 0.293 and 0.393 respectively (2,866 and only 134 panel bookings). Unseen patterns have a different composition, so these means are not matched-group generalization estimates.

Even after original-group purging, selected K-Means has about 44–45% repeated native inputs and GMM about 88–90%. This is consistent with different bookings collapsing to identical lower-dimensional representations. GMM's unseen-pattern panel means remain higher than its seen-pattern means in the tested views; the evidence does not support interpreting its 96% original overlap rate as a 96% leakage rate or as proof that overlap manufactured its Silhouette score. The small unseen-pattern sample and dependence within booking patterns limit the strength of this conclusion.

## Recommendation

Keep the GMM configuration. Keep four-group K-Means as the current descriptive service/party segmentation, but qualify its temporal robustness and the baseline-versus-optimized claims. These checks do not justify automatic changes to cluster count or a new tuning search. If the intended goal changes to strong future-period performance, K-Means merits a separate development study with a protected future evaluation protocol. New data would be needed for a genuinely untouched post-review test.

The report should distinguish historical test evidence, reused development validation, these retrospective temporal results and full-cohort in-sample descriptions. No result establishes ground-truth segmentation accuracy or measured operational benefit.

## Evidence and reproduction

Run `python -m src.clustering.research.robustness_review` once to create the isolated evidence, then `python -m src.clustering.research.robustness_review_summary` to render this review. Existing review evidence is not overwritten by the experiment. Detailed metrics, conditional overlap scores, seed agreement, original-unit profiles, temporal memberships, training-only feature lineage and the protected-file verification are stored beside this file. Current published models and report files remain unchanged.
