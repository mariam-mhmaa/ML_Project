"""Plot saved, aligned clustering evidence without fitting models or writing files."""


def plot_cluster_shares(sizes, ax=None):
    if ax is None:
        from matplotlib import pyplot as plt
        _, ax = plt.subplots()
    ax.bar([str(row["cluster"]) for row in sizes], [100 * row["share"] for row in sizes])
    ax.set(xlabel="Cluster", ylabel="Share of evaluation bookings (%)")
    return ax


def plot_reference_projection(coordinates, labels, explained_variance, ax=None):
    if list(coordinates.columns) != ["PC1", "PC2"] or not coordinates.index.equals(labels.index):
        raise ValueError("Provide aligned PC1/PC2 coordinates and cluster labels")
    if ax is None:
        from matplotlib import pyplot as plt
        _, ax = plt.subplots()
    for label, rows in coordinates.groupby(labels):
        ax.scatter(rows.PC1, rows.PC2, s=10, alpha=.45, label=str(label))
    ax.set(xlabel=f"PC1 ({explained_variance[0]:.1%})", ylabel=f"PC2 ({explained_variance[1]:.1%})")
    ax.legend(title="Cluster")
    return ax
