"""Run the training-only Milestone 1 K-Means booking segmentation baseline.

Run from the repository root:
    python src/clustering/run_milestone1_baseline.py

The script never opens the reserved test split. It saves assignments, internal
metrics, cluster sizes, interpretable profiles, a leakage audit, a figure, and
reproducibility metadata under outputs/clustering/.
"""

from __future__ import annotations

import hashlib
import json
import os
import platform
import sys
import tempfile
import joblib
from pathlib import Path
from time import perf_counter

os.environ.setdefault("MPLCONFIGDIR", str(Path(tempfile.gettempdir()) / "cse382-matplotlib"))
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import sklearn
#KMeans groups bookings by their distance to the nearest center
from sklearn.cluster import KMeans
#Higher Silhouette means bookings fit their own group better than the closest other group
#Lower Davies-Bouldin means groups are tighter compared to the gaps between them
from sklearn.metrics import davies_bouldin_score, silhouette_score
#Pipeline runs our Chapter 4 preprocessing before K-Means
from sklearn.pipeline import Pipeline

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.preprocessing.clustering.preprocessing import (  # noqa: E402
    FOCUS_EXCLUSIONS,
    ClusteringFeatureBuilder,
    LEAKAGE_EXCLUSIONS,
    MODEL_FEATURES,
    RANDOM_STATE,
    SOURCE_FEATURES,
    TRAIN_INPUT,
    build_preprocessor,
    load_training_frame,
    prepare_clustering_inputs,
)


# --- Where we save results and which settings we use ---
#We keep the results we can read in outputs and the fitted pipeline we can reuse in artifacts
OUTPUT = PROJECT_ROOT / "outputs/clustering"
ARTIFACT = PROJECT_ROOT / "artifacts/clustering/kmeans_baseline_pipeline.joblib"
#We picked 4 groups as a starting point for Milestone 1
N_CLUSTERS = 4
#We try 10 sets of starting centers for the same 4 groups
N_INIT = 10
#We only sample for the silhouette calculation because comparing pairs of bookings takes time
SILHOUETTE_SAMPLE_SIZE = 10_000


# --- Connect preprocessing to K-Means ---
def build_pipeline() -> Pipeline:
    """Create the full reusable preprocessing-plus-clustering pipeline."""
    #The pipeline runs the 3 steps below whenever we fit it on the training bookings
    return Pipeline([
        #The updated feature builder fills missing Children before adding up the guests
        ("features", ClusteringFeatureBuilder()),
        #We apply the log where needed and scale the 8 features before measuring distances
        ("preprocessor", build_preprocessor()),
        #K-Means assigns each booking to its closest center then moves each center to the average of its group
        #It repeats until the centers settle or it reaches the iteration limit
        ("model", KMeans(
            n_clusters=N_CLUSTERS,
            #K-Means++ spreads out the starting centers by favouring points far from the centers already picked
            init="k-means++",
            #We keep the run with the lowest sum of squared distances to the centers
            n_init=N_INIT,
            #Using the same seed lets us repeat the starting choices
            random_state=RANDOM_STATE,
        )),
    ])


# --- Name each group using its strongest feature ---
def _stable_cluster_names(profiles: pd.DataFrame) -> dict[int, str]:
    """Give clusters deterministic descriptive names from dominant profiles."""
    #Cluster numbers have no meaning on their own so we name the groups after fitting
    remaining = set(profiles.index.astype(int))
    names: dict[int, str] = {}
    #We check booking history first, parking second and special requests third
    rules = [
        ("repeat-history guests", "PreviousBookingsNotCanceled_mean"),
        ("parking-space request bookings", "RequiredCarParkingSpaces_mean"),
        ("special-request bookings", "TotalOfSpecialRequests_mean"),
    ]
    for name, column in rules:
        #idxmax gives us the group number with the highest average for this feature
        candidate = int(profiles.loc[list(remaining), column].idxmax())
        names[candidate] = name
        #We remove the group from the list of choices so it only gets one name
        remaining.remove(candidate)
    # With four clusters one residual group remains. Keeping the naming rule
    # explicit prevents subjective manual relabeling after seeing results.
    for cluster in sorted(remaining):
        names[cluster] = "low-request standard bookings"
    return names


# --- Describe the bookings in each group ---
def _build_profiles(features: pd.DataFrame, labels: np.ndarray) -> pd.DataFrame:
    """Summarize cluster characteristics in original, human-readable units."""
    #We use the original guest counts and nights here so we can explain what each group looks like
    labeled = features.copy()
    labeled.insert(0, "cluster", labels)
    #groupby puts the bookings with the same cluster number together
    grouped = labeled.groupby("cluster", sort=True)
    #size counts how many bookings ended up in each group
    parts = [grouped.size().rename("booking_count")]
    for column in MODEL_FEATURES:
        parts.extend([
            #The mean is the average and the median is the middle value after sorting
            grouped[column].mean().rename(f"{column}_mean"),
            grouped[column].median().rename(f"{column}_median"),
        ])
    #axis=1 puts the counts and averages next to each other in one table
    profiles = pd.concat(parts, axis=1).reset_index()
    #We divide the group count by the total number of bookings to get its share
    profiles.insert(2, "booking_share", profiles["booking_count"] / len(features))
    names = _stable_cluster_names(profiles.set_index("cluster"))
    profiles.insert(1, "profile_name", profiles["cluster"].map(names))
    return profiles


# --- Draw the heatmap ---
def _save_profile_figure(profiles: pd.DataFrame) -> None:
    """Plot standardized profile means so differently scaled fields compare."""
    means = profiles.set_index("profile_name")[
        [f"{column}_mean" for column in MODEL_FEATURES]
    ].copy()
    means.columns = MODEL_FEATURES
    #We compare the 4 group averages within each column so the heatmap can show days and guest counts together
    standardized = (means - means.mean(axis=0)) / means.std(axis=0, ddof=0)
    fig, ax = plt.subplots(figsize=(12, 5.5), layout="constrained")
    #Each row is a group and each column is one of the 8 features
    image = ax.imshow(standardized, aspect="auto", cmap="RdBu_r", vmin=-2, vmax=2)
    ax.set_xticks(range(len(MODEL_FEATURES)), MODEL_FEATURES, rotation=35, ha="right")
    ax.set_yticks(range(len(standardized)), standardized.index)
    ax.set_title("K-Means cluster profiles (standardized cluster means)")
    ax.set_xlabel("Booking attribute")
    ax.set_ylabel("Descriptive cluster profile")
    fig.colorbar(image, ax=ax, label="Mean relative to the four cluster means")
    #Output: cluster_profile_heatmap.png - We draw the group averages as colours and save the picture here
    fig.savefig(OUTPUT / "cluster_profile_heatmap.png", dpi=170)
    #We close the figure after saving it to free up memory
    plt.close(fig)


# --- Run the Milestone 1 experiment ---
def main() -> None:
    """Fit the baseline, validate it, and write every required result."""
    #This is where the actual run starts using only train.csv
    raw = load_training_frame()
    pipeline = build_pipeline()

    # --- Fit K-Means and time the run ---
    #We time the whole pipeline including preprocessing
    started = perf_counter()
    #fit_predict learns the centers and gives us one group number per booking
    labels = pipeline.fit_predict(raw)
    fit_seconds = perf_counter() - started
    #named_steps lets us go back to a fitted step without fitting it again
    features = pipeline.named_steps["features"].transform(raw)
    #We use the scaled numbers for distance scores and the original units for the profiles
    transformed = pipeline.named_steps["preprocessor"].transform(features)

    # --- Check the four groups and their inputs ---
    #Check that every booking got a label and all 4 groups are present
    if len(labels) != len(features) or np.unique(labels).size != N_CLUSTERS:
        raise RuntimeError("K-Means did not assign every row to the requested four clusters")
    #Missing or infinite numbers would make the distances unreliable
    if not np.isfinite(transformed).all():
        raise RuntimeError("Clustering representation contains non-finite values")

    # A fixed random sample makes the O(n^2) Silhouette calculation reproducible
    # and practical. Davies-Bouldin is linear enough to use all training rows.
    # --- Measure how well the groups are separated ---
    #We use up to 10,000 bookings for silhouette even though we fitted on all 63,329
    silhouette_rows = min(SILHOUETTE_SAMPLE_SIZE, len(features))
    #Higher silhouette means bookings tend to be closer to their own group than the next closest one
    silhouette = silhouette_score(
        transformed,
        labels,
        sample_size=silhouette_rows,
        random_state=RANDOM_STATE,
    )
    #Lower Davies-Bouldin means groups are tighter compared with the distance between their centers
    davies_bouldin = davies_bouldin_score(transformed, labels)

    OUTPUT.mkdir(parents=True, exist_ok=True)
    numeric = prepare_clustering_inputs(raw)
    # --- Review bookings with missing child counts ---
    #We check which rows needed an estimate so we can review what changed
    missing_children = numeric["Children"].isna()
    #statistics_[0] gives us the median learned for Children
    child_median = float(pipeline.named_steps["features"].child_imputer_.statistics_[0])
    child_audit = numeric.loc[missing_children, ["Adults", "Children", "Babies"]].copy()
    child_audit.insert(0, "shared_train_record_number", np.flatnonzero(missing_children) + 1)
    child_audit["estimated_Children"] = child_median
    child_audit["TotalGuests"] = features.loc[missing_children, "TotalGuests"]
    #Output: children_imputation_audit.csv - We save the rows with missing Children and the counts we filled in
    child_audit.to_csv(OUTPUT / "children_imputation_audit.csv", index=False)
    # --- Save each booking and its group ---
    #We save each booking number beside its group so we can look it up later
    assignments = pd.DataFrame({
        "shared_train_record_number": np.arange(1, len(features) + 1),
        "cluster": labels,
    })
    #Output: cluster_assignments.csv - We pair each training record number with the group (0 to 3) from fit_predict
    assignments.to_csv(OUTPUT / "cluster_assignments.csv", index=False)

    # --- Save group sizes and averages ---
    #We summarize each group to see what the bookings have in common
    profiles = _build_profiles(features, labels)
    #Output: cluster_profiles.csv - We save the mean and median of each feature for each group
    profiles.to_csv(OUTPUT / "cluster_profiles.csv", index=False)
    #Output: cluster_sizes.csv - We keep only the group number, name, booking count and share from the profiles
    profiles[["cluster", "profile_name", "booking_count", "booking_share"]].to_csv(
        OUTPUT / "cluster_sizes.csv", index=False
    )

    metrics = pd.DataFrame([{
        "algorithm": "KMeans",
        "configuration": "milestone1_untuned_baseline",
        "n_clusters": N_CLUSTERS,
        "training_rows": len(features),
        "silhouette_score": silhouette,
        "silhouette_sample_rows": silhouette_rows,
        "davies_bouldin_index": davies_bouldin,
        #Inertia adds up the squared distances from each booking to its own center
        "inertia": pipeline.named_steps["model"].inertia_,
        "fit_seconds": fit_seconds,
    }])
    #Output: baseline_metrics.csv - We save the scores and how long the pipeline took to fit
    metrics.to_csv(OUTPUT / "baseline_metrics.csv", index=False)

    # --- Explain our choices for all 31 columns ---
    #The audit explains why we kept or left out each original column
    audit_rows = []
    for column in SOURCE_FEATURES:
        audit_rows.append({
            "source_column": column,
            "decision": "included_or_used_in_derived_feature",
            "reason": "Booking-creation attribute used in the behavioural segmentation.",
        })
    for column, reason in LEAKAGE_EXCLUSIONS.items():
        audit_rows.append({"source_column": column, "decision": "excluded_leakage_risk", "reason": reason})
    for column, reason in FOCUS_EXCLUSIONS.items():
        audit_rows.append({"source_column": column, "decision": "excluded_baseline_focus", "reason": reason})
    audit = pd.DataFrame(audit_rows).sort_values("source_column")
    #We check that we accounted for all 31 columns in the data
    if set(audit["source_column"]) != set(raw.columns):
        raise RuntimeError("Leakage audit must account for all 31 H2 source columns")
    #Output: leakage_audit.csv - We save why we kept or left out each of the 31 columns
    audit.to_csv(OUTPUT / "leakage_audit.csv", index=False)
    _save_profile_figure(profiles)

    ARTIFACT.parent.mkdir(parents=True, exist_ok=True)
    # --- Save the pipeline and check it still works ---
    #Output: kmeans_baseline_pipeline.joblib - We save the fitted preprocessing steps and K-Means together
    joblib.dump(pipeline, ARTIFACT, compress=3)
    reloaded = joblib.load(ARTIFACT)
    #We try the first 25 bookings again to check that saving and loading kept the same predictions
    np.testing.assert_array_equal(reloaded.predict(raw.iloc[:25]), pipeline.predict(raw.iloc[:25]))

    # --- Record how we ran the experiment ---
    #We record the data, settings and library versions so we can repeat the experiment
    metadata = {
        "milestone": 1,
        "revision": "shared_training_median_children_before_total_guests",
        "purpose": "Discover training-set booking behaviour segments without outcome labels.",
        "training_input": str(TRAIN_INPUT.relative_to(PROJECT_ROOT)),
        "training_input_sha256": hashlib.sha256(TRAIN_INPUT.read_bytes()).hexdigest(),
        "test_data_used": False,
        "source_features": SOURCE_FEATURES,
        "model_features": MODEL_FEATURES,
        "derived_features": {
            "TotalNights": "StaysInWeekendNights + StaysInWeekNights",
            "TotalGuests": "Adults + Children + Babies",
        },
        "preprocessing": {
            "missing_values": "Training median of Children, fitted before TotalGuests is calculated; never impute TotalGuests.",
            "children_median": child_median,
            "missing_children_rows": int(missing_children.sum()),
            "skew": "log1p for LeadTime, TotalNights, PreviousCancellations, and PreviousBookingsNotCanceled.",
            "scaling": "StandardScaler on all eight model features before Euclidean K-Means.",
        },
        "algorithm": {
            "name": "KMeans",
            "parameters": pipeline.named_steps["model"].get_params(deep=True),
            "parameter_status": "Initial untuned baseline; k=4 chosen a priori for a compact interpretable segmentation.",
        },
        "metrics": {
            "silhouette_score": silhouette,
            "silhouette_sample_rows": silhouette_rows,
            "silhouette_sampling": "Fixed random sample from all training rows, random_state=42.",
            "davies_bouldin_index": davies_bouldin,
            "inertia": pipeline.named_steps["model"].inertia_,
        },
        "versions": {
            "python": platform.python_version(),
            "pandas": pd.__version__,
            "numpy": np.__version__,
            "scikit_learn": sklearn.__version__,
            "matplotlib": matplotlib.__version__,
            "joblib": joblib.__version__,
        },
        "artifact": str(ARTIFACT.relative_to(PROJECT_ROOT)),
        "artifact_reload_verified": True,
        "source_sha256": {
            str(path.relative_to(PROJECT_ROOT)): hashlib.sha256(path.read_bytes()).hexdigest()
            for path in [Path(__file__), PROJECT_ROOT / "src/preprocessing/shared.py",
                         PROJECT_ROOT / "src/preprocessing/clustering/preprocessing.py"]
        },
    }
    #Output: experiment_metadata.json - We record the data, settings, scores and library versions for this run
    (OUTPUT / "experiment_metadata.json").write_text(
        json.dumps(metadata, indent=2) + "\n", encoding="utf-8"
    )

    print(metrics.to_string(index=False))
    print("\nCluster sizes and descriptive names:")
    print(profiles[["cluster", "profile_name", "booking_count", "booking_share"]].to_string(index=False))
    print("\nFinal test split was not opened. This is an untuned Milestone 1 baseline.")


# --- Start the script ---
#Only start the experiment when we run this file directly
if __name__ == "__main__":
    main()
