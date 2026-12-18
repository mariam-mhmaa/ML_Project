# Comparing hotel booking segments

Use four-group K-Means for differentiated service planning, GMM for uncertainty around booking timing, and the two-group hierarchy for identifying a small segment of larger parties. These are descriptive patterns. Operational benefits would need separate evidence.

## How the comparison works

The [approved study](completion_report.md) at commit e3aed24 supplies four frozen rows per scoring view. Its [checklist](completion_checklist.md) covers K-Means and GMM. The [combined CSV](../../outputs/clustering/member5/comparison.csv) adds two hierarchical configurations. The earlier 5,000-row pilot is superseded here.

- Development preprocessing uses the 44,329 fitting bookings. Validation uses the same 9,499 booking IDs for every configuration and informed selection. No independent test claim applies.
- Full descriptive scoring covers all 79,163 bookings with a positive recorded guest count out of 79,330. K-Means and GMM were refitted on that population. The hierarchy retains its development tree. This compares segmentation pipelines under different fitting budgets.
- Each population uses the same fixed 3,000 IDs for silhouette across methods and both reference spaces. Davies-Bouldin and Calinski-Harabasz use the entire scoring population. Higher silhouette and Calinski-Harabasz and lower Davies-Bouldin are preferable within a view. Native metrics in the CSV describe only the respective representation.
- The comparison uses Member 4's Comparison evaluator and align_labels check on stable booking IDs. Panel hashes are in [panels.json](../../outputs/clustering/member5/panels.json). Tree times exclude preprocessing, cutting, assignment and scoring. Cuts share a tree fit. Runtime comparisons are approximate across machines.

## Hierarchical method

A uniform sample without replacement of 5,000 fitting bookings (seed 42) limits the quadratic distance cost to about 12.5 million pairs versus over 3 billion for the full cohort. Rare patterns may be missed. The baseline cuts a Ward Euclidean tree into four groups using the compact representation.

The [30 validation trials](../../outputs/clustering/member5/search.csv) cross two representations, three linkage and distance pairs (Ward Euclidean, average Euclidean, average Manhattan), and cuts from two through six. Timing uses standardized log lead time and nights. Compact adds standardized guests, weighted weekend share and transformed, standardized and weighted special requests to represent party size and service needs. Both are numeric and require no nominal encoding. Neither ADR, cancellation outcomes nor reservation status enter the fit or selection.

Sample members keep their tree labels. Other bookings go to the closest fitted group mean in Euclidean space or coordinate median in Manhattan space. These prototypes minimize squared Euclidean or absolute deviations within a group. This extension approximates assignment and can differ from rebuilding a tree or applying average linkage directly.

Require every validation group to cover at least 1%. Maximize the smaller of the two reference silhouettes. Break ties by lower worst Davies-Bouldin and then fewer groups. Compact average Euclidean with two groups won. See the [baseline tree](../../outputs/clustering/member5/baseline_tree.png), [selected tree](../../outputs/clustering/member5/optimized_tree.png), [baseline PCA](../../outputs/clustering/member5/baseline_pca.png) and [selected PCA](../../outputs/clustering/member5/optimized_pca.png). PCA only illustrates fitted sample labels.

## Interpretation

The optimized hierarchy leads on silhouette and Davies-Bouldin in both shared spaces but has lower Calinski-Harabasz than the other optimized methods. Its [smaller group](../../outputs/clustering/member5/profiles.csv) contains 3,427 bookings averaging 3.57 guests and 48 days of lead time versus 1.88 guests and 113 days for the other 75,736. Review capacity and requests for larger groups. The broad majority loses distinctions retained by the four-group baseline.

K-Means distinguishes longer stays with requests, larger parties, short-notice short stays and advance bookings with few requests. GMM leads on full-cohort Calinski-Harabasz in both views. It distinguishes advance from near-arrival bookings. About 14.15% have maximum membership below 0.8, indicating uncertain assignments. Do not equate membership with accuracy or compare likelihood and inertia.

## Reproduction

Run `python -m src.clustering.member5_compare` followed by `python gui/build.py`. Run `python -m src.clustering.completion restore` once to restore approved live segments locally. No optimization runs at app startup.

## Full descriptive cohort

### Behaviour reference

| Model | Groups | Fit rows | Fit seconds | Silhouette | Davies-Bouldin | Calinski-Harabasz |
|---|---:|---:|---:|---:|---:|---:|
| gmm baseline | 4 | 79163 | 1.1337 | 0.1267 | 2.3405 | 8855.6235 |
| gmm optimized | 2 | 79163 | 0.3181 | 0.2830 | 1.5545 | 22295.4998 |
| hierarchical baseline | 4 | 5000 | 0.7526 | 0.1927 | 1.7299 | 15332.6239 |
| hierarchical optimized | 2 | 5000 | 0.7992 | 0.3659 | 1.4879 | 6586.1741 |
| kmeans baseline | 4 | 79163 | 0.6858 | 0.0768 | 4.2163 | 10991.1440 |
| kmeans optimized | 4 | 79163 | 0.2365 | 0.2089 | 1.7114 | 16807.4099 |

### Mixed reference

| Model | Groups | Fit rows | Fit seconds | Silhouette | Davies-Bouldin | Calinski-Harabasz |
|---|---:|---:|---:|---:|---:|---:|
| gmm baseline | 4 | 79163 | 1.1337 | 0.0512 | 3.9536 | 4586.2806 |
| gmm optimized | 2 | 79163 | 0.3181 | 0.1274 | 2.6621 | 7956.7842 |
| hierarchical baseline | 4 | 5000 | 0.7526 | 0.0890 | 2.5549 | 6661.9607 |
| hierarchical optimized | 2 | 5000 | 0.7992 | 0.1921 | 1.9877 | 3256.1679 |
| kmeans baseline | 4 | 79163 | 0.6858 | 0.0581 | 4.2134 | 6638.9693 |
| kmeans optimized | 4 | 79163 | 0.2365 | 0.1009 | 2.4735 | 7157.2219 |

## Reused validation

### Behaviour reference

| Model | Groups | Fit rows | Fit seconds | Silhouette | Davies-Bouldin | Calinski-Harabasz |
|---|---:|---:|---:|---:|---:|---:|
| gmm baseline | 4 | 44329 | 1.2477 | 0.1530 | 2.2021 | 1163.6364 |
| gmm optimized | 2 | 44329 | 0.1660 | 0.2970 | 1.6050 | 2273.3890 |
| hierarchical baseline | 4 | 5000 | 0.7526 | 0.1846 | 1.7484 | 1678.9170 |
| hierarchical optimized | 2 | 5000 | 0.7992 | 0.3832 | 1.5128 | 810.0815 |
| kmeans baseline | 4 | 44329 | 0.6919 | 0.0553 | 3.0402 | 1173.5657 |
| kmeans optimized | 4 | 44329 | 0.3375 | 0.1989 | 1.7381 | 1807.4619 |

### Mixed reference

| Model | Groups | Fit rows | Fit seconds | Silhouette | Davies-Bouldin | Calinski-Harabasz |
|---|---:|---:|---:|---:|---:|---:|
| gmm baseline | 4 | 44329 | 1.2477 | 0.0573 | 3.3096 | 525.1857 |
| gmm optimized | 2 | 44329 | 0.1660 | 0.1317 | 2.6969 | 820.8036 |
| hierarchical baseline | 4 | 5000 | 0.7526 | 0.0931 | 2.5834 | 750.6374 |
| hierarchical optimized | 2 | 5000 | 0.7992 | 0.2038 | 1.9975 | 400.1831 |
| kmeans baseline | 4 | 44329 | 0.6919 | 0.0450 | 3.3691 | 784.7297 |
| kmeans optimized | 4 | 44329 | 0.3375 | 0.1008 | 2.5281 | 798.2197 |
