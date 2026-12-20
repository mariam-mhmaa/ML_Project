"""Render the isolated robustness review without changing the published report."""
from pathlib import Path
import json

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from src.preprocessing.clustering.population import ROOT


OUTPUT = ROOT / "outputs/clustering/robustness_review"


def main():
    data = pd.read_csv(OUTPUT / "metrics.csv")
    overlap = pd.read_csv(OUTPUT / "pattern_overlap.csv")
    stability = pd.read_csv(OUTPUT / "seed_stability.csv")
    protocol = json.loads((OUTPUT / "protocol.json").read_text())
    scopes = ["temporal_70", "temporal_70_group_purged", "temporal_80", "temporal_80_group_purged"]
    labels = ["Feb 15\nearlier fit", "Feb 15\ngroup-purged fit", "Apr 25\nearlier fit", "Apr 25\ngroup-purged fit"]
    plt.rcParams.update({"font.size":9,"axes.spines.top":False,"axes.spines.right":False,"axes.labelcolor":"#243e48"})
    fig, axes = plt.subplots(2, 2, figsize=(10, 6.8))
    for i, algorithm in enumerate(["kmeans", "gmm"]):
        for j, space in enumerate(["behaviour_reference", "mixed_reference"]):
            for role, color, marker in [("baseline", "#a7bbb9", "s"), ("optimized", "#007c79", "o")]:
                rows = data.loc[data.model.eq(f"{algorithm}_{role}") & data.space.eq(space)].set_index("scope").loc[scopes]
                axes[i,j].plot(range(4), rows.silhouette, marker=marker, lw=1.6, color=color, label=role.title())
            axes[i,j].set(xticks=range(4),xticklabels=labels,ylabel="Later-arrival Silhouette",title=f"{'K-Means' if i==0 else 'GMM'} | {'Behaviour' if j==0 else 'Mixed'} reference")
            axes[i,j].legend(frameon=False)
    fig.tight_layout(pad=1.5)
    fig.savefig(OUTPUT / "temporal_quality.png",dpi=300,bbox_inches="tight")
    plt.close(fig)
    fig, axes = plt.subplots(1,2,figsize=(10,3.7))
    for i,key in enumerate(["kmeans_optimized","gmm_optimized"]):
        rows=overlap.loc[overlap.model.eq(key)&overlap.space.eq("behaviour_reference")].copy()
        order=["original_reused_validation",*scopes]
        for pattern,delta,color in [("seen",-.16,"#007c79"),("unseen",.16,"#bc5934")]:
            a=rows.loc[rows.pattern.eq(pattern)].set_index("scope").loc[order]
            bars=axes[i].bar(np.arange(5)+delta,a.mean_panel_silhouette,width=.30,color=color,label=pattern.title()+" input pattern")
            for bar,count in zip(bars,a.panel_rows):axes[i].text(bar.get_x()+bar.get_width()/2,bar.get_height()+.006,str(count),ha="center",fontsize=7)
        axes[i].set(xticks=range(5),xticklabels=["Original\nvalidation","Feb\nordinary","Feb\npurged","Apr\nordinary","Apr\npurged"],ylim=(0,.52),ylabel="Mean panel Silhouette in behaviour reference",title="K-Means" if i==0 else "GMM")
        axes[i].legend(frameon=False,fontsize=7,loc="upper left")
    fig.tight_layout(pad=1.5)
    fig.savefig(OUTPUT / "seen_unseen_patterns.png",dpi=300,bbox_inches="tight")
    plt.close(fig)

    text = ["# Retrospective clustering robustness review", "",
        "The current GMM remains supported for broad timing segmentation. The four-group K-Means remains interpretable and repeatable, but shows weaker temporal separation and does not consistently beat its baseline. The checks support retaining both for descriptive use with revised evaluation claims, rather than automatically changing the fitted models.", "",
        "## Scope and safeguards", "",
        "Only the 53,828 original fitting and validation bookings enter this study. The 9,501 historical clustering test bookings and the supervised test population are excluded from fitting, scoring and cutoff selection. Calendar metadata is read from raw H2 and aligned to development IDs; the supervised test CSV is not parsed. The date basis is scheduled arrival, not an observed booking-creation timestamp. Therefore this assesses transfer to later scheduled arrivals, not a prospective booking-time deployment.", "",
        "The two cutoff fractions (70% and 80%) and seeds (42, 17, 73) were fixed before observing scores. Four pipeline configurations retain their recorded parameters. Every imputer, scaler, category encoding and scoring reference is fitted on earlier rows only. No model, configuration, published result, report or dashboard is overwritten. All 94 protected source, result and saved-pipeline files retain identical bytes.", "",
        "This is a retrospective robustness study. H2 has already been explored, and many later-arrival rows were in the original development fit. Fresh evaluation estimators exclude every later evaluation row, so there is no fit/evaluation row overlap within these checks. They are not a new untouched test.", "",
        "## Historical test provenance", "",
        "The archived 9,501-booking test scores belong to eight-group bounded K-Means and a three-component, nine-PC tied-covariance GMM, together with their baselines. They are not test scores for the current four-group compact K-Means or two-input, two-component GMM. Refitting later on the full cohort does not invalidate the archived measurements for those earlier configurations.", "",
        "## Chronological partitions", "", "| Later period begins | Earlier fit | Later evaluation | Fit after original-group purge | Earlier rows removed |", "|---|---:|---:|---:|---:|"]
    for row in protocol["cutoffs"]:
        text.append(f"| {row['cutoff']} | {row['earlier_rows']:,} | {row['later_rows']:,} | {row['purged_fit_rows']:,} | {row['removed_rows']:,} |")
    text += ["", "The group-purged variant removes all earlier fitting bookings whose original 15-feature group occurs in the later evaluation population. Assertions verify zero original-group overlap. The later evaluation population is unchanged between ordinary and purged variants for each cutoff. Estimator preprocessing and reference transforms are relearned for each variant; therefore changes between variants also reflect changes in fitted scaling/reference bounds. Direct baseline-versus-selected comparisons within a variant share the same evaluation geometry.", "",
        "## Selected model quality", "", "| Cutoff and fitting rule | Model | Behaviour SS | Behaviour DBI | Mixed SS | Mixed DBI |", "|---|---|---:|---:|---:|---:|"]
    for scope in scopes:
        for key,label in [("kmeans_optimized","K-Means"),("gmm_optimized","GMM")]:
            rows=data.loc[data.scope.eq(scope)&data.model.eq(key)].set_index("space")
            b,m=rows.loc["behaviour_reference"],rows.loc["mixed_reference"]
            text.append(f"| {scope} | {label} | {b.silhouette:.3f} | {b.davies_bouldin:.3f} | {m.silhouette:.3f} | {m.davies_bouldin:.3f} |")
    text += ["", "![Temporal comparisons](temporal_quality.png)", "",
        "GMM's selected configuration improves on its baseline in both reference Silhouettes, both DBIs and both CH scores in all four temporal variants. Its broad near-arrival and advance profiles remain recognizable. Alternative seeds are less identical than on the original validation set: minimum ARI is 0.925, rather than an assertion of perfect seed invariance.", "",
        "K-Means behaviour Silhouette ranges from 0.132 to 0.192 and mixed Silhouette from 0.067 to 0.093. Its baseline has higher behaviour Silhouette in three of four variants and higher mixed Silhouette in all four. Selected K-Means nevertheless has better behaviour DBI and CH in all four variants, while mixed DBI/CH comparisons are mixed. Baseline groups can be small (about 1.4–1.7% minimum share); selected K-Means retains substantial groups (about 12.4–15.2% minimum share). These trade-offs prevent a claim of universal baseline superiority or universal optimization gains.", "",
        "Seed repeatability remains strong for selected K-Means (minimum ARI 0.993). Later-arrival profiles retain larger parties (mean about 3.22 guests), short-notice short stays (median 7–9 lead days and one night), and request/stay differences. The exact request-rich and few-request boundaries move under stricter fitting populations. Reproducibility under seeds is not evidence of temporal validity by itself.", "",
        "## Repeated reduced input patterns", "", "![Seen and unseen patterns](seen_unseen_patterns.png)", "",
        "The labels above bars are panel counts. Conditional means are computed from each row's Silhouette against the same full 3,000-booking panel, rather than recomputing separate clustering tasks after deleting seen rows. No confidence intervals or causal effect of overlap is claimed.", "",
        "On original validation, K-Means panel Silhouette is 0.221 for seen patterns and 0.169 for unseen patterns (1,740 and 1,260 panel bookings). GMM is 0.293 and 0.393 respectively (2,866 and only 134 panel bookings). Unseen patterns have a different composition, so these means are not matched-group generalization estimates.", "",
        "Even after original-group purging, selected K-Means has about 44–45% repeated native inputs and GMM about 88–90%. This is consistent with different bookings collapsing to identical lower-dimensional representations. GMM's unseen-pattern panel means remain higher than its seen-pattern means in the tested views; the evidence does not support interpreting its 96% original overlap rate as a 96% leakage rate or as proof that overlap manufactured its Silhouette score. The small unseen-pattern sample and dependence within booking patterns limit the strength of this conclusion.", "",
        "## Recommendation", "",
        "Keep the GMM configuration. Keep four-group K-Means as the current descriptive service/party segmentation, but qualify its temporal robustness and the baseline-versus-optimized claims. These checks do not justify automatic changes to cluster count or a new tuning search. If the intended goal changes to strong future-period performance, K-Means merits a separate development study with a protected future evaluation protocol. New data would be needed for a genuinely untouched post-review test.", "",
        "The report should distinguish historical test evidence, reused development validation, these retrospective temporal results and full-cohort in-sample descriptions. No result establishes ground-truth segmentation accuracy or measured operational benefit.", "",
        "## Evidence and reproduction", "",
        "Run `python -m src.clustering.research.robustness_review` once to create the isolated evidence, then `python -m src.clustering.research.robustness_review_summary` to render this review. Existing review evidence is not overwritten by the experiment. Detailed metrics, conditional overlap scores, seed agreement, original-unit profiles, temporal memberships, training-only feature lineage and the protected-file verification are stored beside this file. Current published models and report files remain unchanged."]
    (OUTPUT / "review.md").write_text("\n".join(text)+"\n",encoding="utf-8")
    print("Saved review.md and two 300-dpi figures.")


if __name__ == "__main__":
    main()
