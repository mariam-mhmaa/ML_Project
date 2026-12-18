"""Create Phase 2 figures from saved metrics, assignments and booking profiles."""

import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
from matplotlib import pyplot as plt
import numpy as np
import pandas as pd

from src.clustering.visualizations import plot_reference_projection


COLORS = {"native": "#8C4A71", "primary": "#176765", "no_history": "#B65A1B"}
LABELS = {"native": "Native", "primary": "Primary reference", "no_history": "No-history reference"}


def _save(fig, output, name):
    fig.savefig(output / f"{name}.png", dpi=180, bbox_inches="tight", facecolor="white")
    plt.close(fig)


def _metric_lines(ax, table, metric):
    for view, color in COLORS.items():
        ax.plot(table.k, table[f"{view}_{metric}"], "o-", color=color, label=LABELS[view], linewidth=1.8)
    ax.grid(axis="y", alpha=.18)
    ax.set(xlabel="Number of clusters", xticks=table.k)


def render(output, baseline, candidates):
    output = Path(output)
    charts = output / "figures"
    charts.mkdir(exist_ok=True)
    table = pd.read_csv(output / "comparison.csv")
    sweep = table.loc[table.stage.isin(["baseline", "cluster_count"]) & table.status.eq("completed")].sort_values("k")
    profiles = sweep.loc[sweep.k.ge(2)]
    fig, ax = plt.subplots(figsize=(7.6, 4.3), layout="constrained")
    ax.plot(sweep.k, sweep.fit_inertia / 1000, "o-", color="#176765", linewidth=2)
    ax.set(title="Mixed K-Means fit inertia", xlabel="Number of clusters", ylabel="Inertia (thousands)", xticks=sweep.k)
    ax.grid(axis="y", alpha=.18)
    _save(fig, charts, "elbow")
    fig, axes = plt.subplots(1, 3, figsize=(14, 4.4), layout="constrained")
    for ax, metric, title in zip(axes, ["silhouette", "davies_bouldin", "calinski_harabasz"],
                                  ["Silhouette (3,000 rows)", "Davies–Bouldin (9,499 rows)", "Calinski–Harabasz (9,499 rows)"], strict=True):
        _metric_lines(ax, profiles, metric)
        ax.set_title(title)
    axes[0].legend(fontsize=8)
    _save(fig, charts, "cluster_count_metrics")

    fig, ax = plt.subplots(figsize=(8.7, 4.5), layout="constrained")
    plot = np.zeros((len(profiles), int(profiles.k.max())))
    for i, counts in enumerate(profiles.cluster_counts):
        shares = sorted([int(value) / 9499 for value in counts.split()], reverse=True)
        plot[i, :len(shares)] = shares
    for j, color in enumerate(plt.colormaps["viridis"](np.linspace(.12, .92, plot.shape[1]))):
        ax.bar(profiles.k, 100 * plot[:, j], bottom=100 * plot[:, :j].sum(axis=1), color=color)
    ax.set(title="Validation cluster shares, sorted by size within each K", xlabel="Number of clusters", ylabel="Share (%)",
           xticks=profiles.k)
    _save(fig, charts, "cluster_count_sizes")

    fig, ax = plt.subplots(figsize=(7.4, 4.2), layout="constrained")
    sizes = baseline["cluster_sizes"]
    ax.bar([f"Cluster {x['cluster']}" for x in sizes], [100 * x["share"] for x in sizes], color="#176765")
    ax.set(title="Fresh K=4 baseline on validation bookings", ylabel="Share (%)")
    ax.bar_label(ax.containers[0], labels=[f"{x['count']:,} ({x['share']:.1%})" for x in sizes], padding=3)
    ax.set_ylim(0, max(x["share"] for x in sizes) * 117)
    _save(fig, charts, "baseline_sizes")

    ablations = table.loc[table.stage.isin(["baseline", "feature_screen"]) & table.status.eq("completed")]
    ablations = ablations.sort_values("primary_silhouette")
    fig, axes = plt.subplots(1, 2, figsize=(12, 8), layout="constrained")
    offsets = np.arange(len(ablations))
    for ax, views in zip(axes, [("native", "primary"), ("primary", "no_history")], strict=True):
        for view, offset in zip(views, [-.18, .18], strict=True):
            ax.scatter(ablations[f"{view}_silhouette"], offsets + offset, label=LABELS[view], color=COLORS[view], s=28)
        ax.axvline(0, linewidth=.8, color="#646B72")
        ax.set(xlabel="Validation silhouette", yticks=offsets, yticklabels=ablations.representation.str.replace("_", " "))
        ax.grid(axis="y", alpha=.13)
        ax.legend(loc="lower right", fontsize=8)
    axes[0].set_title("Native and primary reference")
    axes[1].set_title("Primary and no-history reference")
    _save(fig, charts, "feature_ablation")

    coords = pd.read_csv(output / "frozen" / "reference_pca_coordinates.csv", index_col="booking_id")
    explained = json.loads((output / "frozen" / "reference_pca.json").read_text(encoding="utf-8"))["explained_variance_ratio"]
    fig, axes = plt.subplots(1, len(candidates), figsize=(5 * len(candidates), 4.8), layout="constrained", squeeze=False)
    for ax, candidate in zip(axes[0], candidates, strict=True):
        labels = pd.read_csv(candidate["paths"]["validation_assignments"], index_col="booking_id").cluster.loc[coords.index]
        plot_reference_projection(coords, labels, explained, ax=ax)
        ax.set_title(f"{candidate['representation'].replace('_', ' ')} · K={candidate['k']}")
        ax.legend(markerscale=1.6, fontsize=7, ncol=2)
    fig.suptitle("Same validation bookings in the primary reference PCA")
    _save(fig, charts, "common_pca")

    fields = {"LeadTime": "Lead days", "TotalNights": "Nights", "TotalGuestsObserved": "Guests",
              "TotalOfSpecialRequests": "Requests", "HasChildrenObserved": "Children",
              "HasRecordedHistory": "Recorded history", "IsRepeatedGuest": "Repeat flag", "HasParkingRequest": "Parking"}
    fig, axes = plt.subplots(1, len(candidates), figsize=(5.2 * len(candidates), 5), layout="constrained", squeeze=False)
    for ax, candidate in zip(axes[0], candidates, strict=True):
        profile = pd.read_csv(candidate["paths"]["profiles"])
        subset = profile.loc[profile.field.isin(fields) & profile.statistic.isin(["mean", "positive_share"])].copy()
        means = subset.pivot(index="cluster", columns="field", values="value").reindex(columns=fields)
        overall = subset.drop_duplicates("field").set_index("field").overall_value.reindex(fields)
        # Relative to the same validation baseline, using a symmetric scale for the display.
        ratio = (means - overall).div(means + overall).fillna(0)
        image = ax.imshow(ratio, aspect="auto", cmap="RdBu_r", vmin=-1, vmax=1)
        ax.set(xticks=range(len(fields)), xticklabels=list(fields.values()), yticks=range(len(means)),
               yticklabels=means.index, ylabel="Cluster", title=f"{candidate['representation'].replace('_', ' ')} · K={candidate['k']}")
        ax.tick_params(axis="x", rotation=55)
        for j, (_, row) in enumerate(means.iterrows()):
            for i, number in enumerate(row):
                label = f"{number:.0%}" if i >= 4 else f"{number:.1f}"
                ax.text(i, j, label, ha="center", va="center", fontsize=7,
                        color="white" if abs(ratio.iloc[j, i]) > .62 else "#20272C")
    fig.colorbar(image, ax=list(axes[0]), shrink=.62, label="(Cluster − overall) / (cluster + overall)")
    _save(fig, charts, "cluster_profiles")
