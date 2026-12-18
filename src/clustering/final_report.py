"""Render portable H2 figures and an offline dashboard from saved results."""

from base64 import b64encode
from html import escape
import io

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from src.clustering.final_evaluation import FREEZE, SUMMARY, read_json
from src.clustering.final_study import OUTPUT, write_result


COLORS = ["#007b79", "#bd4f2d", "#345aaa", "#9850a0", "#6f791d", "#a76816", "#237389", "#705e5a"]
ALGORITHM_LABELS = {"kmeans": "K-Means", "gmm": "GMM"}
SIZING = {"figure.facecolor": "white", "axes.spines.top": False, "axes.spines.right": False,
          "axes.titleweight": "bold", "axes.labelcolor": "#27404c", "xtick.color": "#334f5c",
          "ytick.color": "#334f5c", "font.family": "DejaVu Sans", "grid.alpha": .18}
FIGURES = OUTPUT / "figures"


def figure(fig, name, alt):
    FIGURES.mkdir(parents=True, exist_ok=True)
    fig.tight_layout(pad=1.5)
    buf = io.BytesIO()
    fig.savefig(buf, format="png", dpi=140, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    png = buf.getvalue()
    (FIGURES / f"{name}.png").write_bytes(png)
    return f'<figure><img alt="{escape(alt)}" src="data:image/png;base64,{b64encode(png).decode()}"></figure>'


def table(rows, *, index=False):
    return '<div class="table-scroll">' + rows.to_html(index=index, escape=True, border=0,
                                                      float_format=lambda x: f"{x:.4g}", na_rep="—") + '</div>'


def search_figures(search):
    fig, axes = plt.subplots(1, 3, figsize=(14, 4))
    kmeans = search.loc[search.id.str.fullmatch(r"kmeans-.+-\d+-lloyd-10")]
    for i, (name, rows) in enumerate(kmeans.groupby("representation")):
        rows = rows.sort_values("k")
        for ax, key, title in zip(axes[:2], ("no_history_silhouette", "no_history_davies_bouldin"),
                                  ("Silhouette ↑", "Davies–Bouldin ↓"), strict=True):
            ax.plot(rows.k, rows[key], "o-", lw=1.5, ms=3, color=COLORS[i], label=name.replace("_", " "))
            ax.set(title=title, xlabel="Clusters")
    base = kmeans.loc[kmeans.representation.eq("mixed")].sort_values("k")
    axes[2].plot(base.k, base.inertia, "o-", color=COLORS[0])
    axes[2].set(title="Inertia in mixed inputs", xlabel="Clusters", ylabel="Training squared distance")
    axes[0].legend(frameon=False, fontsize=7)
    fig.suptitle("K-Means cluster-count search · common no-history validation space at left", fontweight="bold")
    km = figure(fig, "kmeans_search", "K-Means Silhouette, Davies–Bouldin and mixed-representation elbow by cluster count")

    fig, axes = plt.subplots(4, 3, figsize=(13, 12), squeeze=False)
    gmm = search.loc[search.id.str.fullmatch(r"gmm-.+-\d+-(diag|tied|full|spherical)-0\.02-2")]
    for (name, block), group in zip(gmm.groupby("representation"), axes, strict=True):
        for i, (covariance, rows) in enumerate(block.groupby(block.id.str.extract(r"-(diag|tied|full|spherical)-")[0])):
            rows = rows.sort_values("k")
            for ax, key, title in zip(group, ("bic", "aic", "no_history_silhouette"),
                                      ("fit BIC ↓", "fit AIC ↓", "validation Silhouette ↑"), strict=True):
                ax.plot(rows.k, rows[key], "o-", ms=3, color=COLORS[i], label=covariance)
                ax.set(title=f"{name.replace('_', ' ')} · {title}", xlabel="Components")
        group[0].legend(frameon=False, fontsize=7)
    fig.suptitle("Gaussian mixtures · compare AIC and BIC within each input representation", fontweight="bold")
    return km + figure(fig, "gmm_search", "GMM AIC, BIC and common validation Silhouette by component count and covariance")


def diagnostic_figures(search):
    data = pd.read_csv(OUTPUT / "diagnostics/fit_distributions.csv")
    fig, axes = plt.subplots(1, 4, figsize=(13, 3.3))
    for i, (name, title) in enumerate(zip(data, ("Lead time (days)", "Stay (nights)", "Guests", "Requests"), strict=True)):
        axes[i].hist(data[name].dropna(), bins=25, color=COLORS[i])
        axes[i].set(yscale="log", xlabel=title, ylabel="Fitting bookings" if i == 0 else "")
    fig.suptitle("H2 fitting distributions · log count axis", fontweight="bold")
    plots = figure(fig, "fitting_distributions", "Fitting-only distributions for lead time, nights, guests and requests")
    matrix = pd.read_csv(OUTPUT / "diagnostics/fit_spearman.csv", index_col=0)
    fields = ["LeadTime", "TotalNights", "StaysInWeekNights", "StaysInWeekendNights", "TotalGuestsObserved",
              "Adults", "Children", "PreviousCancellations", "PreviousBookingsNotCanceled", "IsRepeatedGuest",
              "TotalOfSpecialRequests"]
    fig, ax = plt.subplots(figsize=(8, 6))
    image = ax.imshow(matrix.loc[fields, fields], vmin=-1, vmax=1, cmap="RdBu_r")
    ax.set(xticks=range(len(fields)), yticks=range(len(fields)), title="Fitting-only Spearman rank correlations")
    ax.set_xticklabels(fields, rotation=45, ha="right", fontsize=8)
    ax.set_yticklabels(fields, fontsize=8)
    fig.colorbar(image, ax=ax, label="Spearman ρ")
    plots += figure(fig, "feature_relationships", "Spearman associations of numeric features in the fitting cohort")
    controls = pd.read_csv(OUTPUT / "diagnostics/permutation.csv")
    if not controls.empty:
        fig, ax = plt.subplots(figsize=(9, 3.5))
        ordered = controls.id.drop_duplicates().tolist()
        for y, name in enumerate(ordered):
            score = search.set_index("id").loc[name, "no_history_silhouette"]
            ax.scatter(controls.loc[controls.id.eq(name), "no_history_silhouette"], np.repeat(y, 3), color=COLORS[1],
                       marker="x", label="Block-permuted" if y == 0 else None)
            ax.scatter(score, y, color=COLORS[0], label="Observed" if y == 0 else None)
        ax.set(yticks=range(len(ordered)), yticklabels=ordered, xlabel="Common no-history validation Silhouette",
               title="How much separation survives when booking fields are recombined?")
        ax.legend(frameon=False)
        plots += figure(fig, "permutation_control", "Observed and block-permuted validation Silhouette for representative candidates")
    return plots


def comparison_figure(data):
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.8))
    order = ["kmeans baseline", "kmeans optimized", "gmm baseline", "gmm optimized"]
    for i, (partition, group) in enumerate(data.loc[data.space.eq("no_history")].groupby("partition")):
        labels = group.algorithm + " " + group.role
        group = group.set_index(labels).loc[order]
        for ax, column, title in zip(axes, ("silhouette", "davies_bouldin"), ("Silhouette ↑", "Davies–Bouldin ↓"), strict=True):
            ax.bar(np.arange(4) + (i - .5) * .34, group[column], width=.32, color=COLORS[i], label=partition.title())
            ax.set_xticks(range(4), order, rotation=25, ha="right")
            ax.set_title(title)
    axes[0].legend(frameon=False)
    fig.suptitle("Baseline and optimized models · common no-history geometry", fontweight="bold")
    return figure(fig, "final_comparison", "Baseline and optimized Silhouette and Davies–Bouldin on validation and test")


def stability_figure(stability):
    fig, ax = plt.subplots(figsize=(10, .42 * len(stability.id.unique()) + 1.7))
    labels = stability.id.unique()
    for i, kind in enumerate(("initialization", "group_subsample")):
        for y, name in enumerate(labels):
            vals = stability.loc[stability.id.eq(name) & stability.kind.eq(kind), "ari"]
            ax.scatter(vals, np.repeat(y + (i - .5) * .21, len(vals)), color=COLORS[i], alpha=.8,
                       label=kind.replace("_", " ").title() if y == 0 else None)
    ax.set(yticks=range(len(labels)), yticklabels=labels, xlabel="Adjusted Rand index against anchor validation assignments",
           title="Validation stability under seeds and whole-group subsampling")
    ax.legend(frameon=False, loc="lower left")
    return figure(fig, "stability", "Adjusted Rand index for each seed and group subsample replicate")


def model_panel(partition, name, model, variance):
    dest = OUTPUT / partition / name
    data = pd.read_csv(dest / "panel_projection.csv")
    metrics = read_json(dest / "metrics.json")
    profile = pd.read_csv(dest / "profiles.csv")
    fig, axes = plt.subplots(2, 2, figsize=(10, 7.2))
    ax, shares, silhouette, heat = axes.ravel()
    for cluster, bucket in data.groupby("cluster"):
        shade = COLORS[cluster % len(COLORS)]
        ax.scatter(bucket.pc1, bucket.pc2, s=6, alpha=.32, color=shade, label=str(cluster), edgecolors="none")
        ax.scatter(bucket.pc1.mean(), bucket.pc2.mean(), s=70, marker="X", color=shade, edgecolor="black", linewidth=.6)
    ax.set(title="Common PCA · × projected cluster means", xlabel=f"PC1 ({variance[0]:.1%})", ylabel=f"PC2 ({variance[1]:.1%})")
    ax.legend(frameon=False, ncol=4, title="Cluster", fontsize=8)
    sizes = pd.DataFrame(metrics["sizes"])
    shares.bar(sizes.cluster, sizes.share * 100, color=[COLORS[c % len(COLORS)] for c in sizes.cluster])
    shares.set(title="Full partition · cluster shares", xlabel="Cluster", ylabel="Bookings (%)", xticks=sizes.cluster)
    offset = 0
    if "no_history_silhouette" in data:
        for cluster, bucket in data.groupby("cluster"):
            ordered = bucket.no_history_silhouette.sort_values()
            silhouette.fill_betweenx(np.arange(offset, offset + len(ordered)), 0, ordered, color=COLORS[cluster % len(COLORS)])
            offset += len(ordered)
        silhouette.axvline(data.no_history_silhouette.mean(), linestyle="--", color="#252f40", lw=1)
    silhouette.set(title="Per-booking Silhouette · no-history", xlabel="Silhouette", ylabel="Panel bookings, grouped and sorted")
    fields = {"LeadTime": "Lead days", "TotalNights": "Nights", "TotalGuestsObserved": "Guests",
              "TotalOfSpecialRequests": "Requests", "HasRecordedHistory": "History share", "HasChildrenObserved": "Child share"}
    means = profile.loc[profile.assignment.eq("hard") & profile.statistic.isin(["mean", "positive_share"])
                        & profile.field.isin(fields)]
    values = means.pivot(index="cluster", columns="field", values="value")[list(fields)]
    delta = means.assign(relative_delta=(means.value - means.overall_value) / means.overall_value.replace(0, np.nan))
    delta = delta.pivot(index="cluster", columns="field", values="relative_delta")[list(fields)]
    heat.imshow(delta, aspect="auto", cmap="RdBu_r", vmin=-1, vmax=1)
    for i, j in np.ndindex(values.shape):
        heat.text(j, i, f"{values.iloc[i, j]:.2f}", ha="center", va="center", fontsize=8,
                  color="white" if abs(delta.iloc[i, j]) > .8 else "#17242d")
    heat.set(yticks=range(len(values)), yticklabels=values.index, ylabel="Cluster",
             title="Profile means · color shows relative difference from cohort")
    heat.set_xticks(range(len(fields)), list(fields.values()), rotation=25, ha="right")
    title = f"{ALGORITHM_LABELS[model['algorithm']]} {model['role']}"
    fig.suptitle(f"{title} · {partition.title()} bookings", fontweight="bold")
    plots = figure(fig, f"{partition}_{name}", f"PCA projection, shares, Silhouette and original-unit profiles for {name} on {partition}")
    if "max_probability" in data:
        full = pd.read_csv(dest / "assignments.csv")
        fig, (a, b) = plt.subplots(1, 2, figsize=(8.5, 3.2))
        a.hist(full.max_probability, bins=np.linspace(1 / model["parameters"]["n_components"], 1, 24), color=COLORS[0])
        a.axvline(.8, color=COLORS[1], linestyle="--")
        a.set(title="Maximum membership probability", xlabel="Maximum responsibility", ylabel="Bookings")
        b.hist(full.normalized_entropy, bins=np.linspace(0, 1, 24), color=COLORS[2])
        b.set(title="Membership uncertainty", xlabel="Normalized entropy", ylabel="Bookings")
        plots += figure(fig, f"{partition}_{name}_membership", f"GMM probability and entropy distributions on {partition}")
    selected = profile.loc[profile.statistic.isin(["mean", "positive_share"]) & profile.field.isin(fields)]
    profile_grid = selected.pivot(index=["assignment", "cluster"], columns="field", values="value").reset_index()
    top = pd.read_csv(dest / "distinguishing_characteristics.csv")
    top = top.loc[top.assignment.eq("hard"), ["cluster", "field", "category", "value", "overall_value"]]
    metric_table = pd.DataFrame(metrics["metrics"]).T.rename_axis("Space").reset_index()
    note = f'<p><strong>{escape(model["id"])}</strong> · {metrics["rows"]:,} bookings · {model["search_fit_seconds"]:.3f} s estimator fit · {metrics["collisions"]:,} encoded aliases with fit.</p>'
    note += f'<p>No-history Silhouette after removing exact encoded aliases for sensitivity only <strong>{metrics["sensitivity"]["metrics"]["silhouette"]:.3f}</strong>.</p>'
    if "uncertainty" in metrics["details"]:
        detail = metrics["details"]
        note += (f'<p>Held-out mean log-likelihood {detail["evaluation_log_likelihood"]:.3f} in this model’s inputs. '
                 f'{detail["uncertain_share"]:.1%} of bookings have maximum responsibility below 0.8.</p>')
    return (f'<article class="model-panel" data-view="{partition}/{name}">{note}{table(metric_table)}{plots}'
            f'<details><summary>Original-unit profiles and category differences</summary>{table(profile_grid)}{table(top)}</details>'
            f'<details><summary>Saved hyperparameters and source fields</summary>{table(pd.DataFrame(list(model["parameters"].items()), columns=["Parameter", "Value"]))}'
            f'<p>{escape(", ".join(model["sources"]))}</p></details></article>')


STYLE = """
*{box-sizing:border-box}body{margin:0;background:#edf3f3;color:#192e39;font:16px/1.55 'Segoe UI',Arial,sans-serif}
main{max-width:1320px;margin:auto;padding:24px clamp(16px,5vw,64px) 48px}header{background:#102d3a;color:white;padding:34px clamp(20px,5vw,64px);border-radius:14px}
h1{font-size:clamp(2rem,5vw,3.45rem);margin:0;line-height:1.1;letter-spacing:-.04em}h2{font-size:1.7rem;line-height:1.2}
header p{max-width:80ch;color:#e0eeef}nav{display:flex;gap:18px;flex-wrap:wrap}header a{color:#b8eeea}a{color:#076565}
section{background:white;padding:clamp(14px,3vw,32px);border-radius:12px;margin-top:22px;scroll-margin-top:20px}section h2{margin-top:0}
figure{margin:14px 0}img{width:100%;height:auto;max-width:1150px}label{display:inline-block;font-weight:600;margin-right:16px;margin-bottom:12px}
select,input{background:white;border:1px solid #779299;border-radius:5px;padding:8px;color:#163541;font:inherit}
.table-scroll{overflow:auto;max-height:540px;border:1px solid #d6e3e3;border-radius:7px;margin:14px 0}table{border-collapse:collapse;text-align:left;width:100%;font-size:.87rem}
td,th{padding:7px 10px;white-space:nowrap;border-bottom:1px solid #e2eaea}th{background:#e8f2f2;position:sticky;top:0}tr:nth-child(even){background:#f7fafa}
details{margin:12px 0}summary{cursor:pointer;color:#146869;font-weight:600}footer{margin:18px 0;color:#334f5c}[hidden]{display:none!important}
"""


def main():
    plt.rcParams.update(SIZING)
    frozen = read_json(FREEZE)
    search = pd.read_csv(OUTPUT / "search.csv")
    final = pd.read_csv(SUMMARY)
    stability = pd.DataFrame([run for p in sorted((OUTPUT / "stability").glob("*.json"))
                              for r in [read_json(p)] if r["study_key"] == frozen["study_key"] for run in r["runs"]])
    model_options = "".join(f'<option value="{name}"{" selected" if name == "kmeans_optimized" else ""}>'
                            f'{ALGORITHM_LABELS[model["algorithm"]]} {model["role"]}</option>'
                            for name, model in frozen["models"].items())
    panels = "".join(model_panel(partition, name, model, frozen["evaluation"]["pca_explained_variance"])
                     for partition in ("test", "validation") for name, model in frozen["models"].items())
    selected_columns = ["partition", "algorithm", "role", "space", "silhouette", "davies_bouldin", "fit_seconds"]
    columns = ["id", "status", "converged", "dimensions", "min_share", "primary_silhouette", "primary_davies_bouldin",
               "no_history_silhouette", "no_history_davies_bouldin", "bic", "aic", "fit_seconds", "warnings"]
    counts = frozen["population"]["partition_counts"]
    notes = "".join(f'<li>{escape(reason)}</li>' for reason in frozen["selection"]["rationale"])
    test = final.loc[final.partition.eq("test") & final.space.eq("no_history") & final.role.eq("optimized")]
    cards = " ".join(f'{ALGORITHM_LABELS[row.algorithm]} achieved <strong>{row.silhouette:.3f}</strong> Silhouette and '
                     f'<strong>{row.davies_bouldin:.3f}</strong> Davies–Bouldin.' for row in test.itertuples())
    dashboard = f'''<!doctype html><html lang="en"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>City Hotel | Booking segmentation</title><style>{STYLE}</style><main>
<header><h1>City Hotel booking segments</h1><p>Independent H2 evaluation of K-Means and Gaussian mixtures. {cards} Both scores use the common no-history geometry.</p>
<nav aria-label="Report sections"><a href="#comparison">Comparison</a><a href="#explore">Explore models</a><a href="#search">Search</a><a href="#data">Data checks</a><a href="#stability">Stability</a></nav></header>
<section id="comparison"><h2>Baseline and optimized results</h2>{comparison_figure(final)}{table(final.loc[final.space.ne('native'), selected_columns])}<ul>{notes}</ul></section>
<section id="explore"><h2>Explore models</h2><label>Partition <select id="partition"><option value="test">Independent test</option><option value="validation">Validation</option></select></label>
<label>Configuration <select id="model">{model_options}</select></label>{panels}</section>
<section id="search"><h2>Hyperparameter and representation search</h2>{search_figures(search)}
<label>Filter experiments <input id="filter" type="search" placeholder="e.g. tied or bounded"></label><div id="experiment-table">{table(search[columns])}</div></section>
<section id="data"><h2>Dataset and feature checks</h2><p>H2 contains 79,330 City Hotel bookings and 31 source variables. The inherited shared-training cohort provides {counts['fit']['rows']:,} fitting, {counts['validation']['rows']:,} validation and {counts['test']['rows']:,} independent clustering test bookings. Identical normalized core inputs stay together. Phase 0 aggregate descriptions predate the partition lock.</p>
<p>Preprocessing learns medians, category levels, caps, scales and PCA on fitting rows. The references score bounded booking, stay, guest and service characteristics, with recorded history included only in the primary geometry. The 2-D projection explains {sum(frozen['evaluation']['pca_explained_variance']):.1%} of primary fitting variation.</p>
{diagnostic_figures(search)}<p>Booking groups describe patterns in a retrospective PMS extract. Discrete recording patterns and representation choices can produce apparent separation. GMM responsibilities express model assignment uncertainty. Cohorts from other hotels or time periods would need independent validation.</p></section>
<section id="stability"><h2>Stability and robustness</h2><p>Each anchor was compared with four seed changes and four runs refitted on 80% of fitting groups. ARI compares validation labels across runs. Jaccard overlap tracks the weakest matched segment.</p>
{stability_figure(stability)}{table(stability.groupby(['id','kind'])[['ari','min_jaccard']].agg(['mean','min']).reset_index())}</section>
<footer>Protocol {escape(frozen['protocol'])} · <a href="final_comparison.csv">Comparison CSV</a> · <a href="search.csv">Search CSV</a> · <a href="../../../docs/clustering/final_report.md">Technical report and reproduction</a></footer>
<script>
function selectView() {{const key=document.querySelector('#partition').value+'/'+document.querySelector('#model').value;
document.querySelectorAll('[data-view]').forEach(panel=>panel.hidden=panel.dataset.view!==key);}}
document.querySelectorAll('select').forEach(el=>el.addEventListener('change',selectView));selectView();
document.querySelector('#filter').addEventListener('input',e=>{{const q=e.target.value.trim().toLowerCase();
document.querySelectorAll('#experiment-table tbody tr').forEach(row=>row.hidden=!row.textContent.toLowerCase().includes(q));}});
</script></main></html>'''
    write_result(OUTPUT / "index.html", lambda out: out.write(dashboard))


if __name__ == "__main__":
    main()
