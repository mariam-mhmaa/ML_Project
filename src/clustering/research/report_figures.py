"""Create publication-resolution figures from the frozen study and report supplement."""

from pathlib import Path
import textwrap

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Ellipse, FancyBboxPatch
import numpy as np
import pandas as pd
from sklearn.metrics import silhouette_samples, pairwise_distances
from threadpoolctl import threadpool_limits

from src.clustering.common import read_json, open_population, write_json
from src.clustering.completion import load_descriptive_model, verify_freeze
from src.clustering.visualizations import COLORS, SIZING
from src.preprocessing.clustering.population import ROOT
from src.preprocessing.clustering.transformers import BookingPreprocessor


DATA = ROOT / "outputs/clustering/completion"
REPORT = ROOT / "outputs/clustering/report"
FIGURES = REPORT / "figures"
LABELS = ["K-Means", "GMM", "Hierarchy"]
MODELS = ["kmeans_optimized", "gmm_optimized", "hierarchical_optimized"]
COLORS = COLORS[:8]


def save(fig, name):
    fig.tight_layout(pad=1.15)
    fig.savefig(FIGURES / f"{name}.png", dpi=300, facecolor="white", bbox_inches="tight")
    plt.close(fig)


def profiles(model):
    data = pd.read_csv(DATA / "models" / model / "profiles.csv")
    return data.loc[data.assignment.eq("hard")]


def histogram(axis, field, model, names):
    data = read_json(DATA / "models" / model / "distributions.json")[field]
    overall = np.asarray(data["population"], dtype=float)
    axis.plot(overall / overall.sum() * 100, color="#243e48", ls="--", lw=1.6, label="All bookings")
    for i, (key, values) in enumerate(data["clusters"].items()):
        values = np.asarray(values, dtype=float)
        axis.plot(values / values.sum() * 100, "o-", color=COLORS[int(key)], ms=3.5, lw=1.3,
                  label=names[int(key)])
    axis.set_xticks(range(len(data["bins"])), data["bins"], rotation=25)
    axis.set_ylabel("Within-group share (%)")


def main():
    plt.rcParams.update(SIZING)
    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 9,
                         "axes.titlesize": 10, "axes.labelsize": 9,
                         "legend.fontsize": 8, "xtick.labelsize": 8, "ytick.labelsize": 8})
    FIGURES.mkdir(parents=True, exist_ok=True)
    frozen = verify_freeze()
    search = pd.read_csv(DATA / "search.csv")
    comparison = pd.read_csv(ROOT / "outputs/clustering/member5/comparison.csv")
    supplement = pd.read_csv(REPORT / "sample_budget.csv")
    results = read_json(DATA / "results.json")
    names = read_json(ROOT / "src/clustering/configs/completion_names.json")
    actual_names = {name: [names[name][str(i)]["name"] for i in range(len(results[name]["sizes"]))]
                    for name in ("kmeans_optimized", "gmm_optimized")}

    fig, ax = plt.subplots(figsize=(6.9, 3.5))
    ax.set(xlim=(0, 1), ylim=(0, 1)); ax.axis("off")
    boxes = [(.03, .67, .27, .25, "Raw H2\n79,330 bookings"),
             (.365, .67, .27, .25, "Eligibility filter\n167 no-guests rows excluded\n79,163 bookings retained"),
             (.70, .67, .27, .25, "Coverage audit\nOne label per eligible row\nBoth final models"),
             (.03, .12, .27, .32, "Development\n44,329 fit + 9,499 validation\nPreprocessing learned on fit"),
             (.365, .12, .27, .32, "Freeze selected settings\n4 K-Means groups\n2 Gaussian components"),
             (.70, .12, .27, .32, "Full descriptive fit\n79,163 assignments each\nPreprocessing stays fixed")]
    for x, y, w, h, text in boxes:
        ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.008", facecolor="#e8f3f1", edgecolor="#9bbdb8"))
        ax.text(x + w / 2, y + h / 2, text, ha="center", va="center", fontsize=8.8, linespacing=1.5)
    for first, second in [((.31, .80), (.36, .80)), ((.64, .80), (.69, .80)), ((.30, .28), (.36, .28)), ((.64, .28), (.69, .28)), ((.50, .65), (.165, .46))]:
        ax.annotate("", xy=second, xytext=first, arrowprops={"arrowstyle": "->", "color": "#277b74", "lw": 1.6})
    save(fig, "01_protocol")

    km = search.loc[search.algorithm.eq("kmeans") & search.representation.eq("compact")].sort_values("k")
    fig, axes = plt.subplots(2, 2, figsize=(6.9, 5.0))
    axes[0, 0].plot(km.k, km.inertia / 1000, "o-", color=COLORS[0]); axes[0, 0].set(title="Inertia in the compact representation", ylabel="Squared distance (thousands)")
    for key, label, color in [("native", "Native", COLORS[0]), ("behaviour_reference", "Behaviour", COLORS[1]), ("mixed_reference", "Mixed", COLORS[2])]:
        axes[0, 1].plot(km.k, km[f"{key}_silhouette"], "o-", ms=3, color=color, label=label)
        axes[1, 0].plot(km.k, km[f"{key}_davies_bouldin"], "o-", ms=3, color=color)
    axes[0, 1].set(title="Validation Silhouette", ylabel="Higher is better"); axes[0, 1].legend(frameon=False)
    axes[1, 0].set(title="Validation Davies–Bouldin", ylabel="Lower is better")
    axes[1, 1].bar(km.k, km.min_share * 100, color=COLORS[0]); axes[1, 1].set(title="Smallest validation cluster", ylabel="Share of bookings (%)")
    for ax in axes.ravel():
        ax.set(xlabel="Number of clusters", xticks=km.k); ax.axvline(4, color="#52726f", ls=":", lw=1)
    save(fig, "02_kmeans_count")

    candidates = [("kmeans-bounded-8-lloyd-10", "Mixed bounded, K=8"), ("kmeans-bounded_numeric-3-lloyd-10", "Bounded numeric, K=3"),
                  ("kmeans-compact-4-lloyd-10", "Compact numeric, K=4"), ("kmeans-pca5-3-lloyd-10", "Five PCs, K=3"),
                  ("gmm-pca90-3-tied-0.005-4", "GMM nine PCs, K=3"), ("gmm-pca5-3-tied-0.005-3", "GMM five PCs, K=3"),
                  ("gmm-timing-2-diag-0.005-3", "GMM timing, K=2")]
    view = search.set_index("id").loc[[a for a, _ in candidates]]
    fig, ax = plt.subplots(figsize=(6.9, 3.6)); positions = np.arange(len(view))
    ax.barh(positions - .17, view.behaviour_reference_silhouette, height=.31, color=COLORS[0], label="Behaviour reference")
    ax.barh(positions + .17, view.mixed_reference_silhouette, height=.31, color=COLORS[1], label="Mixed reference")
    ax.set(yticks=positions, yticklabels=[b for _, b in candidates], xlabel="Validation Silhouette", xlim=(-.09, .37)); ax.invert_yaxis()
    ax.axvline(0, color="#566e73", lw=.7); ax.legend(frameon=False, loc="lower center", bbox_to_anchor=(.5, 1.01), ncol=2)
    save(fig, "03_feature_selection")

    gmm = search.loc[search.representation.eq("timing") & search.algorithm.eq("gmm")]
    fig, axes = plt.subplots(2, 2, figsize=(6.9, 4.8))
    for covariance, color in [("diag", COLORS[0]), ("full", COLORS[1])]:
        rows = gmm.loc[gmm.parameter_covariance_type.eq(covariance)].sort_values("k")
        for ax, metric, title in [(axes[0, 0], "aic", "Training AIC"), (axes[0, 1], "bic", "Training BIC"),
                                  (axes[1, 0], "evaluation_log_likelihood", "Mean validation log-likelihood"),
                                  (axes[1, 1], "behaviour_reference_silhouette", "Behaviour validation Silhouette")]:
            scale = 1000 if metric in {"aic", "bic"} else 1
            ax.plot(rows.k, rows[metric] / scale, "o-", color=color, label=covariance)
            ax.set(title=title, xlabel="Number of components", xticks=[2, 3, 4])
            if scale == 1000: ax.set_ylabel("Thousands; lower is better")
    axes[0, 0].legend(frameon=False, title="Covariance")
    axes[1, 0].set_ylabel("Higher is better"); axes[1, 1].set_ylabel("Higher is better")
    save(fig, "04_gmm_selection")

    var = search.loc[search.representation.isin(["pca3", "pca5", "pca90"])].groupby("representation")["variance_retained"].first()
    fig, axes = plt.subplots(1, 2, figsize=(6.9, 2.8))
    values = [var[f"pca{key}"] for key in (3, 5, 90)]
    bars = axes[0].bar(["3 PCs", "5 PCs", "9 PCs"], np.asarray(values) * 100, color=[COLORS[2], COLORS[0], COLORS[1]])
    axes[0].bar_label(bars, fmt="%.1f%%", padding=3, fontsize=8); axes[0].set(ylim=(0, 105), ylabel="Retained fitting variance (%)", title="Mixed no-history PCA")
    audit = read_json(DATA / "projection_loadings.json")["benchmark_primary"]["squared_loading_share_by_field"]
    fields = ["HasRecordedHistory", "MarketSegment", "CustomerType"]
    bottom = np.zeros(2)
    for i, key in enumerate(fields):
        data = np.array([audit[key]["pc1"], audit[key]["pc2"]]) * 100
        axes[1].bar(["PC1", "PC2"], data, bottom=bottom, label=key.replace("HasRecordedHistory", "History flag"), color=COLORS[i]); bottom += data
    axes[1].bar(["PC1", "PC2"], 100 - bottom, bottom=bottom, color="#d3dedc", label="Other fields")
    axes[1].set(ylim=(0, 100), ylabel="Squared loading share (%)", title="Why earlier PCA showed bands")
    axes[1].legend(frameon=False, fontsize=7, loc="upper center", bbox_to_anchor=(.5, -.12), ncol=2)
    save(fig, "05_pca")

    full = comparison.loc[comparison.scope.eq("complete_descriptive_in_sample")]
    order = ["kmeans_baseline", "kmeans_optimized", "gmm_baseline", "gmm_optimized", "hierarchical_baseline", "hierarchical_optimized"]
    fig, axes = plt.subplots(2, 2, figsize=(6.9, 5.0)); x = np.arange(3)
    for j, space in enumerate(["behaviour_reference", "mixed_reference"]):
        rows = full.loc[full.space.eq(space)].set_index("model")
        for i, (metric, title) in enumerate([("silhouette", "Silhouette"), ("davies_bouldin", "Davies–Bouldin")]):
            for role, offset, color in [("baseline", -.17, "#b9d5d0"), ("optimized", .17, COLORS[0])]:
                value = [rows.loc[f"{a}_{role}", metric] for a in ["kmeans", "gmm", "hierarchical"]]
                axes[j, i].bar(x + offset, value, width=.32, color=color, label=role.title())
            axes[j, i].set(xticks=x, xticklabels=LABELS, title=f"{'Behaviour' if j == 0 else 'Mixed'} · {title}")
            axes[j, i].set_ylabel("Higher is better" if i == 0 else "Lower is better")
    axes[0, 0].legend(frameon=False)
    save(fig, "06_baseline_comparison")

    fig, axes = plt.subplots(2, 2, figsize=(6.9, 6.0))
    for j, name in enumerate(["kmeans_optimized", "gmm_optimized"]):
        points = pd.read_csv(DATA / "models" / name / "projection.csv")
        for cluster, bucket in points.groupby("cluster"):
            for ax, fields in [(axes[0, j], ("common_x", "common_y")), (axes[1, j], ("model_x", "model_y"))]:
                ax.scatter(bucket[fields[0]], bucket[fields[1]], color=COLORS[int(cluster)], s=4, alpha=.35, linewidths=0)
        geometry = results[name]["projected_geometry"]
        for cluster, center in enumerate(geometry["centers"]):
            axes[1, j].scatter(*center, marker="X", color=COLORS[cluster], s=55, edgecolors="#223c46", linewidths=.6)
            if geometry["covariances"] is not None:
                values, vectors = np.linalg.eigh(geometry["covariances"][cluster])
                angle = np.degrees(np.arctan2(vectors[1, 1], vectors[0, 1]))
                w, h = 2 * np.sqrt(4.60517 * values[::-1])
                axes[1, j].add_patch(Ellipse(center, w, h, angle=angle, fill=False, color=COLORS[cluster], lw=1.2))
        for i, variance in [(0, read_json(DATA / "projection.json")["explained_variance"]),
                            (1, results[name]["model_projection_explained_variance"])]:
            axes[i, j].set(xlabel=f"PC1 ({variance[0]:.1%})", ylabel=f"PC2 ({variance[1]:.1%})",
                           title=f"{LABELS[j]} · {'common' if i == 0 else 'model'} PCA")
    save(fig, "07_projections")

    fig, axes = plt.subplots(1, 2, figsize=(6.9, 3.0))
    for j, name in enumerate(["kmeans_optimized", "gmm_optimized"]):
        points = pd.read_csv(DATA / "models" / name / "projection.csv")
        for cluster, bucket in points.groupby("cluster"):
            axes[j].scatter(bucket.LeadTime, bucket.TotalNights, s=5, alpha=.35, color=COLORS[int(cluster)], linewidths=0, label=f"Group {cluster}")
        axes[j].set(xlabel="Recorded lead time (days)", ylabel="Recorded stay (nights)", title=LABELS[j])
        axes[j].legend(frameon=False, fontsize=7)
    save(fig, "08_original_axes")

    fig, axes = plt.subplots(2, 2, figsize=(6.9, 4.5))
    short_km = ["Requests", "Larger parties", "Short notice", "Advance, few requests"]
    fields = [("LeadTime", "Lead time (days)"), ("TotalNights", "Nights"), ("TotalGuestsObserved", "Guests"), ("TotalOfSpecialRequests", "Requests")]
    for ax, (field, title) in zip(axes.ravel(), fields, strict=True):
        histogram(ax, field, "kmeans_optimized", short_km); ax.set_title(title)
    handles, labels = axes[0, 0].get_legend_handles_labels()
    axes[0, 0].legend(handles, labels, frameon=False, fontsize=6.8)
    save(fig, "09_kmeans_distributions")

    fig, axes = plt.subplots(1, 2, figsize=(6.9, 3.0))
    for ax, (field, title) in zip(axes, fields[:2], strict=True):
        histogram(ax, field, "gmm_optimized", ["Advance", "Near arrival"]); ax.set_title(title)
    axes[0].legend(frameon=False, fontsize=7)
    save(fig, "10_gmm_distributions")

    assignments = pd.read_csv(DATA / "assignments.csv")
    fig, axes = plt.subplots(1, 2, figsize=(6.9, 2.8))
    axes[0].hist(assignments.gmm_max_probability, bins=np.linspace(.5, 1, 26), color=COLORS[0]); axes[0].axvline(.8, color=COLORS[1], ls="--", lw=1)
    axes[0].set(xlabel="Maximum responsibility", ylabel="Bookings", title="14.15% have probability below 0.80")
    axes[1].hist(assignments.gmm_normalized_entropy, bins=np.linspace(0, 1, 26), color=COLORS[2]); axes[1].set(xlabel="Normalized entropy", ylabel="Bookings", title="Mean uncertainty = 0.296")
    save(fig, "11_uncertainty")

    categories = ["Online TA", "Offline TA/TO", "Groups", "Direct", "Corporate"]
    fig, ax = plt.subplots(figsize=(6.9, 3.3)); x = np.arange(6); bottom = np.zeros(6)
    tables = [profiles(name) for name in ["kmeans_optimized", "gmm_optimized"]]
    for j, category in enumerate(categories + ["Other"]):
        values = []
        for t, n in zip(tables, [4, 2], strict=True):
            for cluster in range(n):
                t2 = t.loc[t.cluster.eq(cluster) & t.field.eq("MarketSegment") & t.statistic.eq("category_share")]
                value = t2.loc[t2.category.eq(category), "value"].sum() if category != "Other" else t2.loc[~t2.category.isin(categories), "value"].sum()
                values.append(value * 100)
        ax.barh(x, values, left=bottom, color=COLORS[j], label=category); bottom += values
    ax.set(yticks=x, yticklabels=["KM · Requests", "KM · Larger parties", "KM · Short notice", "KM · Advance, few requests", "GMM · Advance", "GMM · Near arrival"], xlabel="Within-cluster market composition (%)", xlim=(0, 100))
    ax.invert_yaxis(); ax.legend(frameon=False, loc="lower center", bbox_to_anchor=(.5, 1.01), ncol=3, fontsize=7)
    save(fig, "12_market_profiles")

    stability = []
    selected = ["kmeans-compact-4-lloyd-10", "kmeans-bounded_numeric-3-lloyd-10", "gmm-timing-2-diag-0.005-3", "gmm-pca5-3-tied-0.005-3"]
    fig, axes = plt.subplots(1, 2, figsize=(6.9, 3.0))
    for i, key in enumerate(selected):
        record = read_json(DATA / "stability" / f"{key}.json")
        for kind, offset, color in [("seed", -.12, COLORS[0]), ("sample", .12, COLORS[1])]:
            rows = [r for r in record["runs"] if r["kind"] == kind]
            for ax, metric in zip(axes, ["ari", "min_jaccard"], strict=True):
                ax.scatter([r[metric] for r in rows], [i + offset] * len(rows), color=color, s=20, alpha=.7,
                           label=kind.title() if i == 0 else None)
            stability += [dict(model=key, **r) for r in rows]
    for ax in axes:
        ax.set(yticks=range(4), yticklabels=["KM compact, K=4", "KM bounded, K=3", "GMM timing, K=2", "GMM five PCs, K=3"], xlim=(.45, 1.015)); ax.invert_yaxis()
    axes[0].set_xlabel("Adjusted Rand index"); axes[1].set_xlabel("Weakest matched-cluster Jaccard"); axes[0].legend(frameon=False, fontsize=7)
    save(fig, "13_stability")

    fig, axes = plt.subplots(1, 3, figsize=(6.9, 3.1)); x = np.arange(3)
    for i, (metric, title, scale) in enumerate([("silhouette", "Silhouette ↑", 1), ("davies_bouldin", "DBI ↓", 1), ("calinski_harabasz", "CH ↑ (thousands)", 1000)]):
        for j, space in enumerate(["behaviour_reference", "mixed_reference"]):
            rows = full.loc[full.space.eq(space)].set_index("model").loc[MODELS]
            axes[i].bar(x + (j - .5) * .34, rows[metric] / scale, width=.32, color=COLORS[j], label=["Behaviour", "Mixed"][j])
        axes[i].set(xticks=x, xticklabels=["KM", "GMM", "Hierarchy"], title=title)
    axes[0].legend(frameon=False, fontsize=7)
    save(fig, "14_optimized_comparison")

    hierarchy = pd.read_csv(ROOT / "outputs/clustering/member5/optimized_complete_descriptive_in_sample.csv")
    joined = assignments.merge(hierarchy, on="booking_id", validate="one_to_one")
    fig, ax = plt.subplots(figsize=(6.9, 2.8)); bars = [("K-Means", assignments.kmeans_optimized.value_counts().sort_index()),
                                                     ("GMM", assignments.gmm_optimized.value_counts().sort_index()),
                                                     ("Hierarchy", hierarchy.cluster.value_counts().sort_index())]
    for i, (label, counts) in enumerate(bars):
        start = 0
        for cluster, count in counts.items():
            share = count / len(assignments) * 100
            ax.barh(i, share, left=start, color=COLORS[int(cluster)], height=.5)
            if share > 8: ax.text(start + share / 2, i, f"{share:.1f}%", ha="center", va="center", color="white", fontsize=9)
            else: ax.text(start + share / 2, i, f"{share:.1f}", ha="center", va="center", color="white", fontsize=7)
            start += share
    ax.set(yticks=range(3), yticklabels=LABELS, xlim=(0, 100), xlabel="Share of the same 79,163 eligible bookings (%)"); ax.invert_yaxis()
    save(fig, "15_cluster_sizes")

    fig, axes = plt.subplots(1, 2, figsize=(6.9, 3.3))
    for i, metric in enumerate(["silhouette", "davies_bouldin"]):
        for j, space in enumerate(["behaviour_reference", "mixed_reference"]):
            old = comparison.loc[comparison.scope.eq("reused_validation") & comparison.space.eq(space)].set_index("model").loc[MODELS]
            new = supplement.loc[supplement.scoring_space.eq(space)].set_index("algorithm").loc[["kmeans", "gmm", "hierarchical"]]
            for k, label in enumerate(LABELS):
                axes[i].plot([k - .13, k + .13], [old.iloc[k][metric], new.iloc[k][metric]], color=COLORS[j], lw=1.3)
            axes[i].scatter(np.arange(3) - .13, old[metric], color=COLORS[j], marker="o", s=28, label=f"{['Behaviour', 'Mixed'][j]} main")
            axes[i].scatter(np.arange(3) + .13, new[metric], color=COLORS[j], marker="s", s=27, facecolor="white", label=f"{['Behaviour', 'Mixed'][j]} 5,000")
        axes[i].set(xticks=range(3), xticklabels=LABELS, title=["Validation Silhouette", "Validation Davies–Bouldin"][i])
    axes[0].legend(frameon=False, fontsize=6.8)
    save(fig, "16_equal_budget")

    cross = pd.crosstab(joined.kmeans_optimized, joined.cluster).reindex(range(4))
    fig, axes = plt.subplots(1, 2, figsize=(6.9, 3.3)); ratios = cross / cross.sum(axis=0) * 100
    im = axes[0].imshow(ratios, cmap="YlGnBu", vmin=0, vmax=100, aspect="auto")
    for i, j in np.ndindex(cross.shape):
        axes[0].text(j, i, f"{cross.iloc[i,j]:,}\n({ratios.iloc[i,j]:.1f}%)", ha="center", va="center", fontsize=8,
                     color="white" if ratios.iloc[i,j] > 55 else "#19363e")
    axes[0].set(xticks=[0, 1], xticklabels=["Main hierarchy group", "Smaller group"], yticks=range(4),
                yticklabels=["KM · Requests", "KM · Larger parties", "KM · Short notice", "KM · Advance, few requests"], title="Counts and column percentages")
    gm = pd.crosstab(joined.cluster, joined.gmm_optimized, normalize="index") * 100
    axes[1].bar(["Main group", "Smaller group"], gm[0], color=COLORS[0], label="GMM advance")
    axes[1].bar(["Main group", "Smaller group"], gm[1], bottom=gm[0], color=COLORS[1], label="GMM near arrival")
    axes[1].set(ylim=(0, 100), ylabel="Within-hierarchy share (%)", title="Timing inside the hierarchy groups")
    axes[1].legend(frameon=False, fontsize=7, loc="lower right")
    save(fig, "17_agreement")

    population = open_population(); fitting = population.load_development("fit")
    ref = BookingPreprocessor(frozen["development_protocol"]["references"]["behaviour_reference"]).fit(fitting)
    from src.preprocessing.clustering.completion.cohort import read_descriptive_bookings
    from src.preprocessing.clustering.population import RAW
    raw, _ = read_descriptive_bookings(ROOT, frozen["protected_sources"][RAW])
    panel_ids = pd.read_csv(DATA / "models/kmeans_optimized/projection.csv").booking_id.tolist()
    distances = pairwise_distances(ref.transform(raw.loc[panel_ids]))
    ordered = assignments.set_index("booking_id")
    fig, axes = plt.subplots(1, 2, figsize=(6.9, 3.8))
    diagnostic = {}
    for j, model in enumerate(["kmeans_optimized", "gmm_optimized"]):
        labels = ordered.loc[panel_ids, model]; samples = silhouette_samples(distances, labels, metric="precomputed")
        expected = results[model]["metrics"]["behaviour_reference"]["silhouette"]
        np.testing.assert_allclose(samples.mean(), expected, atol=1e-10)
        offset = 0
        for cluster in sorted(labels.unique()):
            values = np.sort(samples[labels.to_numpy() == cluster]); end = offset + len(values)
            axes[j].fill_betweenx(np.arange(offset, end), 0, values, color=COLORS[int(cluster)], alpha=.85)
            axes[j].text(-.12, (offset + end)/2, str(cluster), fontsize=8); offset = end
        axes[j].axvline(samples.mean(), color="#243e48", ls="--", lw=1)
        axes[j].set(xlabel="Per-booking Silhouette", ylabel="Panel bookings grouped by assigned cluster", title=LABELS[j], xlim=(-.2, .8))
        diagnostic[model] = {"silhouette_mean": float(samples.mean()), "negative_share": float((samples < 0).mean())}
    save(fig, "18_silhouette")
    write_json(REPORT / "figure_checks.json", {"silhouette_panel_checks": diagnostic, "panel_rows": len(panel_ids),
                                               "figure_files": [p.name for p in sorted(FIGURES.glob('*.png'))],
                                               "same_cohort_overlap_counts": cross.to_dict()})
    verify_freeze()
    print(f"Saved {len(list(FIGURES.glob('*.png')))} report figures at 300 dpi.")


if __name__ == "__main__":
    with threadpool_limits(limits=2):
        main()
