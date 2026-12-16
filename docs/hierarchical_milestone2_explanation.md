# Member 5 | Hierarchical booking segmentation

## Question and experimental boundary

Which bookings look alike based on intended stay, party size, requests and prior history at booking creation? A row represents a booking, not a unique customer. The CSV is a snapshot, so creation-time availability of requests is an assumption. Later amendments could affect them.

The runner reads only data/preprocessed/train.csv. The shared training split contains 63,329 bookings. No final supervised test records, outcomes or prices enter feature fitting, tree construction, naming, scoring or selection. See outputs/clustering/hierarchical/leakage_audit.csv for the decision on all 31 columns. Historical cancellations describe prior stays or reservations. The current cancellation, status, status date, later changes, final room assignment, waiting duration and unverified deposit status are excluded. ADR would introduce price segmentation.

## Input representation

The shared training median replaces missing Children before summing Adults, Children and Babies into TotalGuests. TotalNights combines weekday and weekend counts. Both totals avoid counting overlapping inputs twice. LeadTime describes advance planning. IsRepeatedGuest and the two historical booking counts describe prior activity. Parking and special requests describe services. This compact representation matches the team's clustering feature contract. Categorical market and meal fields could support a different segmentation but require explicit weights. Agency and company IDs have no meaningful numeric distance.

Apply log(1+x) to LeadTime, TotalNights and both history counts to reduce skew. Standardize all eight features on the training population before sampling. This keeps a common scale across samples, although rare flags and correlated history variables can exert substantial influence.

## Computational design

A condensed float64 distance vector alone costs 8 n(n-1)/2 bytes, roughly 16 GB for the training split versus 100 MB for 5,000 rows. Use a uniform draw without replacement, seed 42, retaining row order in sample_indices.csv (one-based data rows excluding the header). All cuts use this same sample. For team comparisons use these same rows, preprocessing and score definitions.

In sampling_comparison.csv all absolute mean differences are under 0.03 training standard deviations. Parking requests are less frequent in the sample (1.98% vs 2.42%), as are repeat bookings (2.08% vs 2.35%). Random sampling preserves common patterns reasonably here but offers no guarantee for rare groups.

## Experiment and selection

The initial Ward/Euclidean tree cut at four groups parallels the previous baseline count. Ward minimizes the increase in within-group squared deviation. Single, complete and average use the smallest, largest and average pairwise distance between groups. SciPy builds seven trees using Euclidean and Manhattan distances for these three linkages and Euclidean only for Ward. Nine cuts per tree (2 through 10) give 63 configurations including the baseline. Reusing trees means tree_fit_seconds measures one hierarchy build, excluding scoring and stability trials. Do not sum it over cuts.

All scores use the same eight-dimensional Euclidean evaluation geometry, including for Manhattan-built trees. Silhouette compares a booking's average distance within its group with the nearest alternative group's average. Davies-Bouldin measures relative scatter versus centroid separation. Calinski-Harabasz compares between-group and within-group dispersion. PCA only projects the final labels for display. The first two components explain 24.15% and 17.20%, so visible overlap alone cannot decide quality.

We require at least 50 bookings per group (1% of 5,000) for useful profiles. This is a design choice that can exclude valid niche groups. Seven cuts qualify. Maximize silhouette, resolving ties by higher stability, lower Davies-Bouldin, then smaller k. Stability is mean adjusted Rand agreement on three 80% subsamples without replacement versus the corresponding original labels, with preprocessing held fixed. It tests membership sensitivity within this sample. It does not measure future accuracy.

| Ward cut | Silhouette | Davies-Bouldin | Calinski-Harabasz | Mean ARI |
|---|---:|---:|---:|---:|
| Baseline, k=4 | 0.4369 | 0.8016 | 1121.08 | 1.000 |
| Selected, k=2 | 0.6948 | 0.8843 | 1159.49 | 1.000 |

Complete Manhattan at k=2 comes close (0.6932 silhouette, 0.8672 Davies-Bouldin). Ward wins by the stated criterion. The difference is small. The baseline has better Davies-Bouldin and finer operational detail. Selection and evaluation use the same sample, so these are descriptive results.

## Reading the segments

| Baseline ID | Bookings | Interpretation |
|---|---:|---|
| 0 | 4,476 | General bookings with no previous cancellations or parking requests. Mean stay 3.05 nights. |
| 1 | 330 | Prior cancellation history, mean lead time 222 days and 0.10 special requests. This says nothing definitive about the current outcome. |
| 2 | 106 | Repeat-heavy history, 98.1% returning, average 5.56 earlier successful bookings and median lead time 3 days. |
| 3 | 88 | Parking requests, one space per booking and 2.18 guests on average. Useful for parking planning. |

The selected cut keeps baseline group 2 as optimized group 1 (106 bookings, 2.12%). The other groups merge into optimized group 0 (4,894 bookings, 97.88%), averaging 113 days of lead time and 3.00 nights. The selected cut mainly captures repeat history. It could help review returning guest services but loses the separate parking and prior cancellation profiles. A follow-up sensitivity check could downweight the history block. These groups cannot establish causal effects or classify a new guest automatically.

## Reproduction and handoff

Follow the README instructions. All CSV and PNG outputs are under outputs/clustering/hierarchical. The assignments file joins to training rows by shared_train_record_number and includes both label sets and PCA coordinates. Cluster numbers are local to each cut. The dendrogram collapses the lower branches to 30 leaves for readability. The plotted line indicates the selected cut. The heatmap uses original-unit means expressed in sample standard deviations. Use cluster_profiles.csv for raw means and medians. The figures and tables can be displayed directly without rerunning the search.
