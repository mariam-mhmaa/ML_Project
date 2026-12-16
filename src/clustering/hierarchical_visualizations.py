"""Report figures use the exact assignments and trees used for evaluation."""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy.cluster.hierarchy import dendrogram


def render(folder, sample, scores, choices, trees, ids, variance):
    folder.mkdir(exist_ok=True)
    plt.rcParams.update({"axes.spines.top": False, "axes.spines.right": False,
                         "axes.titleweight": "bold", "font.size": 10})

    def finish(fig, name):
        fig.savefig(folder / (name + ".png"), dpi=160, bbox_inches="tight")
        plt.close(fig)

    for field, title in [("silhouette", "Silhouette (higher is better)"),
                         ("davies_bouldin", "Davies-Bouldin (lower is better)")]:
        fig, ax = plt.subplots(figsize=(9, 4))
        for (method, distance), group in scores.groupby(["linkage", "metric"]):
            ax.plot(group.k, group[field], ".-", label=method + " / " + distance)
        ax.set(xlabel="Clusters", title=title + " | all cuts including small segments")
        ax.legend(loc="center left", bbox_to_anchor=(1, .5), frameon=False)
        finish(fig, field)

    fig, ax = plt.subplots(figsize=(8, 4))
    peaks = scores.groupby(["linkage", "metric"]).silhouette.max().sort_values()
    ax.barh([" / ".join(pair) for pair in peaks.index], peaks, color="#147674")
    ax.set(title="Peak silhouette before size filtering", xlabel="Euclidean silhouette")
    finish(fig, "linkage_comparison")

    palette = plt.get_cmap("tab10")
    fig, panels = plt.subplots(1, 2, figsize=(10, 4), sharey=True)
    for panel, (name, (method, metric, k)) in zip(panels, choices.items()):
        y = ids[name].to_numpy()
        counts = np.bincount(y)
        panel.bar(range(k), counts / len(y), color=[palette(i) for i in range(k)])
        panel.set(title=name.title(), xticks=range(k), xlabel="Cluster ID", ylabel="Booking share")
        scatter, ax = plt.subplots(figsize=(8, 5))
        for i in range(k):
            points = ids[y == i]
            ax.scatter(points.PC1, points.PC2, s=9, alpha=.55, color=palette(i), label=str(i))
        ax.set(title=f"{name.title()} | {method} / {metric} | {len(y):,} bookings",
               xlabel=f"PC1 ({variance[0]:.1%})", ylabel=f"PC2 ({variance[1]:.1%})")
        ax.legend(title="Cluster", loc="center left", bbox_to_anchor=(1, .5))
        finish(scatter, name + "_pca")
    finish(fig, "distribution")

    # Show large merges only. Parentheses count bookings in a collapsed subtree.
    method, metric, k = choices["optimized"]
    tree = trees[method, metric]
    height = tree[[-k, 1-k], 2].mean()
    fig, ax = plt.subplots(figsize=(11, 5))
    dendrogram(tree, truncate_mode="lastp", p=30, color_threshold=height,
               leaf_rotation=90, leaf_font_size=8, ax=ax)
    ax.axhline(height, color="#952440", linestyle="--", label=f"{k} clusters")
    ax.legend()
    ax.set(title=f"Selected hierarchy | {method} / {metric}", ylabel="Merge height",
           xlabel="Collapsed subtree (size) or individual sample index")
    finish(fig, "dendrogram")

    means = ((sample - sample.mean()) / sample.std()).groupby(ids.optimized.to_numpy()).mean()
    fig, ax = plt.subplots(figsize=(10, 4))
    bound = np.abs(means.values).max()
    grid = ax.imshow(means, cmap="RdBu_r", vmin=-bound, vmax=bound, aspect="auto")
    ax.set(yticks=range(k), ylabel="Cluster", title="Selected segments | raw feature means in sample SDs")
    ax.set_xticks(range(8), means.columns, rotation=32, ha="right")
    for (i, j), z in np.ndenumerate(means.values):
        ax.text(j, i, f"{z:.2f}", ha="center", va="center",
                color="white" if abs(z) > bound*.55 else "black")
    fig.colorbar(grid, ax=ax)
    finish(fig, "profile_heatmap")

    fig, axes = plt.subplots(1, 3, figsize=(10, 3.6), layout="constrained")
    for ax, field, title in zip(axes, ["silhouette", "davies_bouldin", "stability_ari"],
                                ["Silhouette (higher)", "Davies-Bouldin (lower)", "Stability ARI (higher)"]):
        values = [scores.set_index(["linkage", "metric", "k"]).loc[key, field]
                  for key in choices.values()]
        bars = ax.bar(list(choices), values, color=["#586e89", "#138379"])
        ax.bar_label(bars, fmt="%.3f")
        ax.margins(y=.18)
        ax.set_title(title, fontsize=11)
    finish(fig, "model_comparison")
