"""Render supplementary figures and the offline review dashboard from saved tables.

No model fitting and no writes to the approved evidence occur in this module.
"""
from html import escape
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from src.clustering.common import read_json, write_json
from src.clustering.research.focused_investigation import OUTPUT
from src.clustering.research.investigation_review import APPROVED_KMEANS, APPROVED_GMM, PROPOSED_GMM
from src.clustering.visualizations import COLORS, SIZING, table


SPACE_LABELS = {"behaviour_reference": "Common behaviour", "mixed_reference": "Common mixed", "native": "Native model"}
FIGURES = OUTPUT / "figures"
SCOPE = "Fit: 44,329 bookings · Reused validation: 9,499 · Silhouette: identical 3,000-booking panel"


def save_figure(figure, filename, title, caption, category, catalog):
    figure.suptitle(title, fontsize=17, fontweight="bold", color="#164b51")
    figure.text(.02, .012, caption, fontsize=9, color="#49666d", wrap=True)
    figure.tight_layout(rect=(0, .075, 1, .93), h_pad=2.2, w_pad=2.5)
    for extension in ["png", "svg"]:
        path = FIGURES / (filename + "." + extension)
        figure.savefig(path, dpi=300, facecolor="white")
        if extension == "svg":
            path.write_bytes(path.read_bytes().replace(b"\r\n", b"\n"))
    plt.close(figure)
    catalog.append(dict(file=filename, title=title, caption=caption, category=category))


def metric_lines(axis, rows, x, metric, *, spaces=("behaviour_reference", "mixed_reference")):
    for space, color in zip(spaces, COLORS):
        axis.plot(rows[x], rows[f"{space}_{metric}"], "o-", color=color, label=SPACE_LABELS[space], ms=4)
    axis.set_title(metric.replace("_", " ").title() + (" ↑" if metric != "davies_bouldin" else " ↓"))
    axis.grid(True)
    axis.legend(fontsize=8)


def count_figures(search, catalog):
    rows = search.loc[search.stages.str.contains("kmeans_count")].sort_values("k")
    figure, axes = plt.subplots(2, 2, figsize=(12, 8))
    for axis, metric in zip(axes.flat, ["silhouette", "davies_bouldin", "calinski_harabasz"]):
        metric_lines(axis, rows, "k", metric)
    axes[1, 1].plot(rows.k, rows.inertia, "o-", color=COLORS[0])
    axes[1, 1].set_title("Fitting inertia ↓ · fixed compact representation")
    axes[1, 1].grid(True)
    for axis in axes.flat:
        axis.set_xlabel("Number of K-Means clusters")
        axis.set_xticks(range(2, 11))
        axis.axvline(4, color="#81979d", ls="--", lw=1)
    save_figure(figure, "kmeans_counts", "K-Means: detail increases, common separation does not", SCOPE + "\nLloyd · K-Means++ · 10 starts · seed 42. Dashed line marks the approved four groups.", "K-Means", catalog)

    rows = search.loc[search.stages.str.contains("kmeans_initialization")]
    figure, axes = plt.subplots(1, 2, figsize=(12, 5.6))
    for count, color in zip([2, 3, 4], COLORS):
        for init, style in [("k-means++", "-"), ("random", "--")]:
            group = rows.loc[(rows.k == count) & (rows.parameter_init == init)].sort_values("parameter_n_init")
            for axis, metric in zip(axes, ["behaviour_reference_silhouette", "inertia"]):
                axis.plot(group.parameter_n_init, group[metric], "o" + style, color=color, label=f"K={count}, {init}")
    axes[0].set_ylabel("Common behaviour Silhouette ↑")
    axes[1].set_ylabel("Fitting inertia ↓ · same representation")
    for axis in axes:
        axis.set_xlabel("Number of starts")
        axis.set_xticks([1, 10, 20])
        axis.grid(True)
    axes[1].legend(fontsize=8)
    save_figure(figure, "kmeans_initialization", "K-Means: initialization and restart budget", SCOPE + "\nLloyd only. Twenty starts add little to the approved four-group solution; one start can find a worse local optimum.", "K-Means", catalog)

    rows = search.loc[search.stages.str.contains("gmm_count_covariance")]
    figure, axes = plt.subplots(2, 2, figsize=(12, 8))
    for covariance, color in zip(["spherical", "diag", "tied", "full"], COLORS):
        group = rows.loc[rows.parameter_covariance_type == covariance].sort_values("k")
        for axis, metric in zip(axes.flat, ["aic", "bic", "evaluation_log_likelihood", "native_silhouette"]):
            axis.plot(group.k, group[metric], "o-", color=color, label=covariance, ms=4)
    for axis, title in zip(axes.flat, ["Fitting AIC ↓", "Fitting BIC ↓", "Validation mean log-likelihood ↑", "Native timing Silhouette ↑"]):
        axis.set_title(title)
        axis.set_xlabel("GMM components")
        axis.set_xticks(range(1, 9))
        axis.grid(True)
        axis.legend(fontsize=8)
    save_figure(figure, "gmm_density_counts", "GMM: density fit and segmentation answer different questions", SCOPE + "\nFixed two-input timing representation · regularization 0.005 · 3 kmeans starts. One-component Silhouette is not applicable.", "GMM", catalog)

    figure, axes = plt.subplots(1, 3, figsize=(15, 5.7))
    for covariance, color in zip(["spherical", "diag", "tied", "full"], COLORS):
        group = rows.loc[rows.parameter_covariance_type == covariance].sort_values("k")
        for axis, metric in zip(axes, ["silhouette", "davies_bouldin", "calinski_harabasz"]):
            axis.plot(group.k, group[f"behaviour_reference_{metric}"], "o-", color=color, label=covariance, ms=4)
    for axis, title in zip(axes, ["Common behaviour Silhouette ↑", "Common behaviour DBI ↓", "Common behaviour CH ↑"]):
        axis.set_title(title, fontsize=11)
        axis.set_xlabel("GMM components")
        axis.set_xticks(range(1, 9))
        axis.grid(True)
    axes[-1].legend(fontsize=8)
    save_figure(figure, "gmm_common_counts", "GMM: two components remain a meaningful segmentation", SCOPE + "\nRegularization 0.005 · 3 kmeans starts. Full mixed-reference results are available in the experiment table.", "GMM", catalog)


def sensitivity_figures(search, catalog):
    rows = search.loc[search.stages.str.contains("gmm_regularization")]
    figure, axes = plt.subplots(2, 2, figsize=(12, 8))
    for (count, covariance), color in zip(rows.groupby(["k", "parameter_covariance_type"]).groups, COLORS):
        group = rows.loc[(rows.k == count) & (rows.parameter_covariance_type == covariance)].sort_values("parameter_reg_covar")
        for axis, metric in zip(axes.flat, ["behaviour_reference_silhouette", "mixed_reference_silhouette", "bic", "evaluation_log_likelihood"]):
            axis.plot(group.parameter_reg_covar, group[metric], "o-", color=color, label=f"{count} · {covariance}")
    for axis, title in zip(axes.flat, ["Common behaviour Silhouette ↑", "Common mixed Silhouette ↑", "Fitting BIC ↓", "Validation mean log-likelihood ↑"]):
        axis.set_title(title)
        axis.set_xscale("log")
        axis.set_xlabel("Covariance regularization")
        axis.grid(True)
        axis.legend(fontsize=8)
    save_figure(figure, "gmm_regularization", "GMM: regularization sensitivity in shortlisted families", SCOPE + "\nAll curves use the same two timing inputs, 3 kmeans starts and seed 42. Low BIC alone does not establish useful clusters.", "GMM", catalog)

    rows = search.loc[search.stages.str.contains("weight_one_factor") | (search.id == APPROVED_KMEANS)].copy()
    rows["label"] = rows.apply(lambda row: "Approved: 0.65 / 0.65" if row.id == APPROVED_KMEANS else f"Requests {row.request_weight:g} / weekend {row.weekend_weight:g}", axis=1)
    change = pd.read_csv(OUTPUT / "weight_partition_changes.csv").set_index("id")
    figure, axes = plt.subplots(1, 2, figsize=(12, 6))
    y = np.arange(len(rows))
    for offset, space, color in [(-.15, "behaviour_reference", COLORS[0]), (.15, "mixed_reference", COLORS[1])]:
        axes[0].barh(y + offset, rows[space + "_silhouette"], height=.28, label=SPACE_LABELS[space], color=color)
    axes[0].set_yticks(y, rows.label)
    axes[0].set_xlabel("Common Silhouette ↑")
    axes[0].legend(fontsize=8)
    axes[1].barh(y, change.loc[rows.id].ari_to_approved, color=COLORS[0])
    axes[1].set_yticks(y, rows.label)
    axes[1].set_xlabel("ARI against approved validation partition ↑")
    axes[1].set_xlim(0, 1.06)
    for axis in axes:
        axis.grid(axis="x")
    save_figure(figure, "weight_sensitivity", "K-Means: one feature weight changes at a time", SCOPE + "\nFour groups · Lloyd · K-Means++ · 10 starts. Coordinate ×√weight gives squared-distance contribution ×weight. Inertia is not compared across weights.", "Weights", catalog)


def comparison_figures(catalog):
    comparison = pd.read_csv(OUTPUT / "controlled_comparison.csv")
    figure, axes = plt.subplots(2, 2, figsize=(13, 8))
    labels = ["A · original", "B · same features", "C · approved", "C · review alternative"]
    for column, algorithm in enumerate(["K-Means", "GMM"]):
        for row, metric in enumerate(["silhouette", "davies_bouldin"]):
            axis = axes[row, column]
            for offset, space, color in [(-.16, "behaviour_reference", COLORS[0]), (.16, "mixed_reference", COLORS[1])]:
                group = comparison.loc[(comparison.algorithm == algorithm) & (comparison.space == space)]
                axis.bar(np.arange(len(group)) + offset, group[metric], width=.3, label=SPACE_LABELS[space], color=color)
            axis.set_xticks(range(4), labels, rotation=12, ha="right", fontsize=9)
            axis.set_title(f"{algorithm} · " + ("Silhouette ↑" if metric == "silhouette" else "DBI ↓"))
            axis.grid(axis="y")
            axis.legend(fontsize=8)
    save_figure(figure, "controlled_comparison", "Separate representation effects from estimator tuning", SCOPE + "\nK-Means review alternative: 20 starts, same weights. GMM review alternative: 2 tied components, regularization 0.01, 3 starts. All scores use common references.", "Comparison", catalog)

    stability = pd.read_csv(OUTPUT / "stability.csv")
    identifiers = list(dict.fromkeys(stability.id))
    names = {identifier: short_name(identifier) for identifier in identifiers}
    figure, axes = plt.subplots(1, 2, figsize=(13, 8))
    for y, identifier in enumerate(identifiers):
        for kind, offset, color in [("seed", -.13, COLORS[0]), ("sample", .13, COLORS[1])]:
            group = stability.loc[(stability.id == identifier) & (stability.kind == kind)]
            for axis, metric in zip(axes, ["ari", "min_jaccard"]):
                axis.scatter(group[metric], np.repeat(y + offset, len(group)), c=color, marker="o", s=24, alpha=.7, label=kind if y == 0 else None)
    for axis, title in zip(axes, ["Overall adjusted Rand agreement ↑", "Weakest matched cluster Jaccard ↑"]):
        axis.set_yticks(range(len(identifiers)), [names[identifier] for identifier in identifiers], fontsize=9)
        axis.set_title(title)
        axis.set_xlim(-.02, 1.04)
        axis.grid(axis="x")
        axis.legend()
    save_figure(figure, "shortlist_stability", "Stability: global agreement can hide a disappearing component", "Validation predictions against seed-42 anchors · seeds 17, 31, 73 · 80% original-group fitting subsets\nPreprocessing is relearned on each subset. Approved-model stability is reused when exactly matching. No pass/fail thresholds are imposed.", "Stability", catalog)

    profiles = pd.read_csv(OUTPUT / "shortlist_profiles.csv")
    identifiers = [APPROVED_KMEANS, "kmeans-compact-3-lloyd-1", "kmeans-compact-2-lloyd-10", "kmeans-compact-4-lloyd-20-TotalOfSpecialRequests-1", APPROVED_GMM, PROPOSED_GMM]
    fields = [("LeadTime_mean", "Lead days"), ("TotalNights_mean", "Nights"), ("TotalGuestsObserved_mean", "Guests"), ("TotalOfSpecialRequests_mean", "Requests"), ("share", "Booking share")]
    figure, axes = plt.subplots(len(identifiers), len(fields), figsize=(15, 14))
    for y, identifier in enumerate(identifiers):
        group = profiles.loc[profiles.id == identifier]
        for x, (field, label) in enumerate(fields):
            axis = axes[y, x]
            axis.barh(group.cluster.astype(str), group[field], color=[COLORS[int(c) % len(COLORS)] for c in group.cluster])
            axis.grid(axis="x")
            if y == 0:
                axis.set_title(label)
            if x == 0:
                axis.set_ylabel(short_name(identifier), fontsize=9)
    save_figure(figure, "candidate_profiles", "Candidate booking profiles in their original units", "9,499 reused validation bookings · values are cluster means, except booking share\nCluster IDs are local to each model and are not aligned across rows. Colours indicate IDs within a model only.", "Profiles", catalog)

    rows = pd.read_csv(OUTPUT / "search.csv")
    rows = rows.loc[rows.origin.str.startswith("Executed")]
    figure, axes = plt.subplots(1, 2, figsize=(11, 5))
    for axis, algorithm, color in zip(axes, ["kmeans", "gmm"], COLORS):
        values = rows.loc[rows.algorithm == algorithm, "fit_seconds"]
        axis.hist(values, bins=10, color=color, edgecolor="white")
        axis.set_title(f"{algorithm.upper()} · {len(values)} newly fitted configurations")
        axis.set_xlabel("Recorded estimator fitting seconds")
        axis.set_ylabel("Configurations")
    save_figure(figure, "fit_runtime", "Recorded computation cost of the supplementary search", "44,329 fitting rows · recorded runs on the same local environment · two BLAS/OpenMP threads\nEstimator-only timings exclude preprocessing/scoring. Search budgets differ; this is not a controlled speed ranking. Reused timings are excluded.", "Runtime", catalog)


def cancellation_figures(catalog):
    folder = OUTPUT / "post_fit_descriptions"
    clusters = pd.read_csv(folder / "cluster_cancellation.csv")
    figure, axes = plt.subplots(1, 2, figsize=(13, 6))
    for axis, algorithm in zip(axes, ["K-Means", "GMM"]):
        rows = clusters.loc[clusters.algorithm == algorithm]
        positions = np.arange(len(rows))
        axis.barh(positions, rows.cancellation_rate * 100, color=COLORS[:len(rows)])
        axis.set_yticks(positions, rows.name, fontsize=9)
        for y, (_, row) in enumerate(rows.iterrows()):
            axis.text(row.cancellation_rate * 100 + .6, y, f"{row.cancellation_rate:.1%} · n={row.bookings:,}", va="center", fontsize=8)
        axis.axvline(rows.cohort_cancellation_rate.iloc[0] * 100, color="#a76816", ls="--", label="Eligible cohort 41.8%")
        axis.set_xlim(0, 86)
        axis.set_title(algorithm + " · approved full-cohort model")
        axis.set_xlabel("Recorded cancellation rate (%)")
        axis.legend(fontsize=8, loc="lower right")
    save_figure(figure, "cluster_cancellation", "Post-clustering cancellation rates in approved segments", "79,163 eligible bookings · published full-cohort assignments · outcome labels joined after candidate review\nDescriptive associations only. Cancellation is never used for fitting, feature selection or hyperparameter selection.", "Cancellation", catalog)

    rows = pd.read_csv(folder / "requests_cancellation.csv")
    figure, axes = plt.subplots(1, 2, figsize=(11, 5.7))
    axes[0].bar(rows.special_requests, rows.cancellation_rate * 100, color=COLORS[0])
    for _, row in rows.iterrows():
        axes[0].text(row.special_requests, row.cancellation_rate * 100 + 1, f"{row.cancellation_rate:.1%}", ha="center", fontsize=9)
    axes[0].set_ylim(0, 65)
    axes[0].set_ylabel("Cancellation rate (%)")
    axes[1].bar(rows.special_requests, rows.bookings, color=COLORS[2])
    axes[1].set_yscale("log")
    axes[1].set_ylabel("Bookings · logarithmic scale")
    for _, row in rows.iterrows():
        axes[1].text(row.special_requests, row.bookings * 1.13, f"{int(row.bookings):,}", ha="center", fontsize=9)
    axes[1].set_ylim(10, 120000)
    for axis in axes:
        axis.set_xlabel("Recorded special-request count")
        axis.set_xticks(range(6))
        axis.grid(axis="y")
    save_figure(figure, "requests_cancellation", "Recorded requests and cancellation: association with a timing caveat", "79,163 eligible bookings · recorded reservation snapshot · post-fitting analysis\nRequests may be added later; cancellation can change the opportunity to accumulate requests. Counts 4–5 have little support. No causal effect is estimated.", "Cancellation", catalog)


def short_name(identifier):
    names = {
        APPROVED_KMEANS: "K-Means 4 · approved",
        "kmeans-compact-4-lloyd-20": "K-Means 4 · 20 starts",
        "kmeans-compact-3-lloyd-1": "K-Means 3 · 1 start",
        "kmeans-compact-2-lloyd-10": "K-Means 2 · 10 starts",
        "kmeans-compact-4-lloyd-20-TotalOfSpecialRequests-1": "K-Means 4 · requests 1",
        APPROVED_GMM: "GMM 2 · approved diagonal",
        PROPOSED_GMM: "GMM 2 · tied 0.01",
        "gmm-timing-2-full-0.0001-3": "GMM 2 · full 0.0001",
        "gmm-timing-8-diag-0.0001-3": "GMM 8 · best BIC",
    }
    return names.get(identifier, identifier)


def render_dashboard(catalog, trials):
    review = read_json(OUTPUT / "candidate_review.json")
    final_selection = read_json(OUTPUT.parent / "completion/freeze.json")["selection"]["optimized"]
    counts = {"trials": len(trials), "reused": sum(row["origin"].startswith("Reused") for row in trials.values())}
    data = dict(trials=list(trials.values()), figures=catalog, review=review, finalDecision=final_selection,
                profiles=pd.read_csv(OUTPUT / "shortlist_profiles.csv").to_dict(orient="records"),
                weights=pd.read_csv(OUTPUT / "weight_profiles.csv").to_dict(orient="records"),
                stability=pd.read_csv(OUTPUT / "stability.csv").fillna("").to_dict(orient="records"))
    payload = json.dumps(data, ensure_ascii=False, allow_nan=False).replace("<", "\\u003c")
    template = (Path(__file__).parent / "templates/investigation.html").read_text(encoding="utf-8")
    cancellation = pd.read_csv(OUTPUT / "post_fit_descriptions/cluster_cancellation.csv")
    controlled = pd.read_csv(OUTPUT / "controlled_comparison.csv")
    # The underlying investigation ledger keeps its historical recommendation.
    # Only the current presentation label changes after the final user decision.
    controlled["role"] = controlled["role"].replace({"C · proposed for review": "C · tied alternative · not selected"})
    for placeholder, value in {
        "__PAYLOAD__": payload, "__COUNT__": str(counts["trials"]), "__REUSED__": str(counts["reused"]),
        "__CONTROL_TABLE__": table(controlled.loc[lambda frame: frame.space.ne("native"), ["algorithm", "role", "space", "silhouette", "davies_bouldin", "calinski_harabasz"]]),
        "__CANCELLATION__": table(cancellation[["algorithm", "name", "bookings", "cancellation_rate"]]),
        "__WEIGHT_TABLE__": table(pd.read_csv(OUTPUT / "weight_partition_changes.csv")),
    }.items():
        template = template.replace(placeholder, value)
    (OUTPUT / "index.html").write_text(template, encoding="utf-8", newline="\n")


def main():
    FIGURES.mkdir(parents=True, exist_ok=True)
    plt.rcParams.update(SIZING)
    search = pd.read_csv(OUTPUT / "search.csv")
    catalog = []
    count_figures(search, catalog)
    sensitivity_figures(search, catalog)
    comparison_figures(catalog)
    cancellation_figures(catalog)
    write_json(OUTPUT / "figure_catalog.json", catalog)
    render_dashboard(catalog, read_json(OUTPUT / "trials.json"))
    print(f"Rendered {len(catalog)} figures as 300-DPI PNG and vector SVG, plus the offline dashboard.")


if __name__ == "__main__":
    main()
