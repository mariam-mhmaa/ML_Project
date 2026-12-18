# Clustering app and hierarchical comparison handoff

## App integration

Open `outputs/clustering/final/index.html` as a local page or serve it as a static route. The page embeds its figures, tables and controls. Keep the relative directory layout if the app should also offer CSV downloads. Use `outputs/clustering/final/final_comparison.csv` for the four baseline and optimized configurations on validation and independent test. The `space` column identifies primary, no-history or native scoring geometry. Use primary and no-history rows for cross-algorithm comparisons. `search.csv` contains development tuning results with run IDs, fit times, warnings and model-specific metrics.

From Python, load once and reuse the fitted booking-input pipeline:

```python
import pandas as pd

from src.clustering.final_cli import assign, load_model

pipeline, metadata = load_model("gmm")
bookings = pd.read_csv("outputs/clustering/final/demo_bookings.csv", dtype=str, keep_default_na=False)
results = assign(pipeline, bookings)
```

`load_model` accepts `"kmeans"` or `"gmm"`, and `role="baseline"` or `"optimized"`. It checks the artifact's SHA-256 against the freeze before loading. Display `metadata["id"]` and validate that bookings contain the case-sensitive raw columns in `metadata["sources"]`. `assign` preserves input row order and returns integer `cluster` values. GMM returns `max_probability` and one `responsibility_<cluster>` column per component. Cluster IDs are local to a configuration. Use the cluster names and characteristics in the technical report when displaying them. Input rows should reflect the recorded H2 booking snapshot. The fitting manifests under `outputs/clustering/final/features/` document the original source variables and learned transformations.

The GUI can use the saved dashboard and tables for clustering analysis and continue to use the team's own fitted artifacts for supervised predictions. From a submission ZIP, run `python -m src.clustering.final_restore` to recreate and validate the local artifacts before starting the app. Include the dashboard, figures, result tables, Python code, configuration and reproduction instructions in the submission ZIP. Exclude serialized fitted pipelines and reference/PCA artifacts throughout the package, including older Phase 2 `.joblib` files in `outputs/`.

## Hierarchical comparison

The common validation population is the ordered 9,499 `booking_id` values from `Population.load_development("validation")` for manifest `h2-987be5f609f33094`. Use `open_population()` from `src.clustering.final_study` to locate or reproduce that manifest. The Development API returns only fit and validation features. It supplies no supervised labels.

Fit hierarchical baseline and tuned configurations on approved fitting rows. A representative or whole-group subset is possible when the full agglomerative fit is impractical. Record sampling seed, row IDs, training size, representation, linkage, distance, parameters and elapsed time. Include a dendrogram derived from the same fitted subset or a clearly documented visualization subset. For a shared out-of-sample comparison, define and validate an assignment rule on fitting data. One option for Ward/Euclidean is assigning new bookings to the nearest fitted group centroid in the hierarchical model's own fitted representation. For other linkage/proximity choices, validate a rule consistent with that proximity. Document the rule and the difference between its held-out labels and fitted agglomerative membership.

Export one CSV for each configuration with exactly `booking_id,cluster` and complete validation coverage. Use nonnegative integer cluster labels. Score both files with the unchanged reference artifacts and panel:

```powershell
python -m src.clustering.final_cli compare-hierarchical --input path/to/hierarchical_validation_baseline.csv
python -m src.clustering.final_cli compare-hierarchical --input path/to/hierarchical_validation_optimized.csv
```

The scorer verifies population identity, rejects missing, extra or duplicate IDs, restores manifest order and returns common primary/no-history Silhouette, Davies–Bouldin, Calinski–Harabasz and cluster sizes. Its output includes the panel digest and population identifiers. These can be checked against the K-Means and GMM evaluation evidence. The baseline and tuned hierarchical outputs should include runtime and cluster profiles alongside those scores. Scores from a smaller subset or from native hierarchical coordinates need their own population and geometry labels.

Agree on and save the hierarchical configuration, fitted artifact, holdout assignment rule and evaluation protocol before releasing test features for her final evaluation. For the joint demo, add her final baseline and tuned results alongside the K-Means and GMM rows. The preliminary hierarchical experiment is archived historical context. The current handoff awaits her replacement artifacts, the joint comparison and confirmation that the team GUI loads the clustering view.
