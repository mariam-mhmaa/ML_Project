"""Build the portable full-cohort explorer from saved clustering evidence."""

from base64 import b64encode
from html import escape
import io
import json

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Ellipse
import numpy as np
import pandas as pd

from src.clustering.completion_study import OUTPUT
from src.clustering.final_evaluation import read_json
from src.clustering.final_report import COLORS, SIZING, table
from src.clustering.final_study import write_result
from src.preprocessing.clustering.population import ROOT


FIGURES = OUTPUT / "figures"
NAMES = ROOT / "src/clustering/configs/completion_names.json"
FIELDS = {"LeadTime": "Lead days", "TotalNights": "Nights", "TotalGuestsObserved": "Guests",
          "TotalOfSpecialRequests": "Requests"}
ALGORITHMS = {"kmeans": "K-Means", "gmm": "Gaussian mixture"}


def picture(fig, name, alt):
    fig.tight_layout(pad=1.5, rect=(0, .14, 1, 1) if fig.legends else None)
    buffer = io.BytesIO()
    fig.savefig(buffer, format="png", dpi=128, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    png = buffer.getvalue()
    (FIGURES / f"{name}.png").write_bytes(png)
    return f'<figure><img alt="{escape(alt)}" src="data:image/png;base64,{b64encode(png).decode()}"></figure>'


def model_figure(name, panel, model, notes, common):
    fig, axes = plt.subplots(1, 3, figsize=(13.8, 4.2))
    for (cluster, rows) in panel.groupby("cluster"):
        color = COLORS[int(cluster) % len(COLORS)]
        label = notes[str(cluster)]["name"]
        for ax, x, y in zip(axes, ("LeadTime", "common_x", "model_x"), ("TotalNights", "common_y", "model_y"), strict=True):
            ax.scatter(rows[x], rows[y], color=color, label=label, s=7, alpha=.29, linewidths=0, rasterized=True)
    geo = model["projected_geometry"]
    for cluster, (x, y) in enumerate(geo["centers"]):
        color = COLORS[cluster % len(COLORS)]
        axes[2].scatter([x], [y], marker="X", s=70, color=color, edgecolor="#253642", linewidth=.6)
        if geo["covariances"] is not None:
            values, vectors = np.linalg.eigh(np.asarray(geo["covariances"][cluster]))
            angle = float(np.degrees(np.arctan2(vectors[1, 1], vectors[0, 1])))
            width, height = 2 * np.sqrt(4.605170 * np.maximum(values[::-1], 0))
            axes[2].add_patch(Ellipse((x, y), float(width), float(height), angle=angle, fill=False, color=color, lw=1.4))
    def pc(v):
        return {"xlabel": f"PC1 ({v[0]:.1%})", "ylabel": f"PC2 ({v[1]:.1%})"}
    axes[0].set(title="Original booking units", xlabel="Lead days", ylabel="Nights")
    axes[1].set(title="Common mixed-input PCA", **pc(common))
    marker = "centroids" if model["algorithm"] == "kmeans" else "means and 90% ellipses"
    axes[2].set(title=f"Model-space PCA · {marker}", **pc(model["model_projection_explained_variance"]))
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="outside lower center", ncol=2, frameon=False, fontsize=8, markerscale=1.8)
    fig.suptitle(f"{ALGORITHMS[model['algorithm']]} · {name.split('_', 1)[1].title()}", fontweight="bold")
    return picture(fig, f"{name}_projections", f"Original-unit, common PCA and model PCA plots for {name}; fitted center markers are on model PCA")


def comparison_figures(search, compare, results):
    kmeans = search.loc[search.algorithm.eq("kmeans")]
    gmm = search.loc[search.algorithm.eq("gmm")]
    fig, axes = plt.subplots(1, 3, figsize=(13, 3.9))
    for name, block in kmeans.groupby("representation", sort=False):
        if len(block) < 3:
            continue
        block = block.sort_values("k")
        axes[0].plot(block.k, block.inertia / block.inertia.iloc[0], "o-", ms=3, label=name.replace("_", " "))
    axes[0].set(title="K-Means elbow by representation", xlabel="Clusters", ylabel="Inertia / first tested count")
    axes[0].legend(frameon=False, fontsize=7)
    for (name, cov), block in gmm.loc[gmm.representation.isin(["timing", "timing_party", "pca5"])].groupby(
            ["representation", "parameter_covariance_type"], sort=False):
        block = block.sort_values("k")
        axes[1].plot(block.k, block.bic - block.bic.min(), "o-", ms=3, label=f"{name} {cov}")
    axes[1].set(title="GMM count and covariance", xlabel="Components", ylabel="BIC above series minimum")
    axes[1].legend(frameon=False, fontsize=7)
    for i, (label, items) in enumerate(search.groupby("algorithm")):
        axes[2].scatter(items.behaviour_reference_silhouette, items.mixed_reference_silhouette,
                        c=COLORS[i], alpha=.7, s=14, label=ALGORITHMS[label])
    axes[2].set(title="Two validation views", xlabel="Behaviour-only Silhouette", ylabel="Mixed-reference Silhouette")
    axes[2].legend(frameon=False, fontsize=8)
    first = picture(fig, "development_search", "K-Means elbow, GMM BIC and validation metrics across the targeted development search")
    fig, axes = plt.subplots(2, 2, figsize=(10.8, 6.5))
    cases = ("reused_validation", "complete_descriptive_in_sample")
    order = list(results)
    short_names = [a.replace("kmeans", "KM").replace("gmm", "GMM").replace("_", "\n") for a in order]
    for j, case in enumerate(cases):
        for i, (metric, title) in enumerate((("silhouette", "Silhouette ↑"), ("davies_bouldin", "Davies–Bouldin ↓"))):
            ax = axes[j, i]
            for idx, (space, label) in enumerate((("behaviour_reference", "Behaviour"), ("mixed_reference", "Mixed"))):
                values = compare.loc[compare.scope.eq(case) & compare.space.eq(space)].set_index("model").loc[order, metric]
                ax.bar(np.arange(len(order)) + (.34 * (idx - .5)), values, width=.32, color=COLORS[idx], label=label)
            ax.set_xticks(range(len(order)), short_names)
            ax.set(title=f"{['Development validation', 'Complete cohort · in sample'][j]} · {title}")
            if j == 0 and i == 0:
                ax.legend(frameon=False, fontsize=8)
    return first + picture(fig, "baseline_comparison", "Baseline and optimized Silhouette and Davies–Bouldin in the two shared geometries")


def stability_figure(stability):
    fig, axes = plt.subplots(1, 2, figsize=(10, 4))
    items = list(stability.groupby("id"))
    for i, (identifier, block) in enumerate(items):
        for j, kind in enumerate(("seed", "sample")):
            values = block.loc[block.kind.eq(kind)]
            for key, ax in zip(("ari", "min_jaccard"), axes, strict=True):
                ax.scatter(values[key], np.full(len(values), i + .2 * (j - .5)), color=COLORS[j], s=16,
                           label=("Seeds", "Group subsets")[j] if i == 0 else None)
    axes[0].set(yticks=range(len(items)), yticklabels=[k for k, _ in items], xlabel="Adjusted Rand index")
    axes[1].set(yticks=range(len(items)), yticklabels=[], xlabel="Weakest matched cluster Jaccard")
    axes[1].legend(frameon=False, fontsize=8)
    fig.suptitle("Validation stability across six refits per shortlisted configuration", fontweight="bold")
    return picture(fig, "stability", "Seed and whole-group subsampling stability for shortlisted representations")


def uncertainty_picture():
    data = pd.read_csv(OUTPUT / "assignments.csv", usecols=["gmm_optimized", "gmm_max_probability", "gmm_normalized_entropy"])
    fig, axes = plt.subplots(1, 2, figsize=(9, 3.5))
    bins = np.linspace(0, 1, 21)
    for ax, name, label in zip(axes, ("gmm_max_probability", "gmm_normalized_entropy"),
                                ("Maximum membership probability", "Normalized entropy"), strict=True):
        ax.hist(data[name], bins=bins, color=COLORS[0])
        ax.set(xlabel=label, ylabel="Bookings", xlim=(0, 1))
    axes[0].axvline(.8, ls="--", lw=1, color=COLORS[1])
    return picture(fig, "gmm_uncertainty", "Maximum membership and entropy for the full optimized GMM cohort")


def population_picture(results, notes):
    fig, axes = plt.subplots(2, 2, figsize=(10, 6), sharex=True)
    for ax, (name, model) in zip(axes.ravel(), results.items(), strict=True):
        sizes = model["sizes"]
        labels = [notes[name][str(c["cluster"])]["name"] for c in sizes]
        values = [c["share"] * 100 for c in sizes]
        bars = ax.barh(labels, values, color=[COLORS[c["cluster"] % len(COLORS)] for c in sizes])
        ax.bar_label(bars, fmt="%.1f%%", padding=3, fontsize=8)
        ax.invert_yaxis()
        ax.set(title=f"{ALGORITHMS[model['algorithm']]} · {name.split('_', 1)[1]}", xlim=(0, 88), xlabel="Eligible bookings (%)")
    return picture(fig, "cluster_sizes", "Counts as shares of the full eligible cohort for all baseline and optimized clusters")


def model_data(name, model, named, explained):
    folder = OUTPUT / "models" / name
    profiles = pd.read_csv(folder / "profiles.csv").query('assignment == "hard"')
    panel = pd.read_csv(folder / "projection.csv")
    metrics = model["uncertainty"]
    hist = read_json(folder / "distributions.json")
    result = {"points": [], "clusters": [], "projection": model["projected_geometry"], "name": model["id"],
              "modelVariance": sum(model["model_projection_explained_variance"]), "commonVariance": sum(explained),
              "uncertainty": metrics, "fitSeconds": model["fitting_seconds"]}
    sample_columns = ["cluster", "LeadTime", "TotalNights", "common_x", "common_y", "model_x", "model_y"]
    result["points"] = panel[sample_columns].round(5).to_numpy().tolist()
    for size in model["sizes"]:
        cluster = size["cluster"]
        rows = profiles.loc[profiles.cluster.eq(cluster)]
        core_rows = rows.loc[rows.field.isin(FIELDS) & rows.statistic.isin(["mean", "median"])]
        category = rows.loc[rows.statistic.eq("category_share") & rows.field.isin(["MarketSegment", "Meal", "CustomerType", "ReservedRoomType"])]
        category = category.sort_values(["field", "value"], ascending=[True, False]).groupby("field").head(3)
        profiles_data = [dict(field=FIELDS[r.field], stat=r.statistic, value=r.value, overall=r.overall_value) for r in core_rows.itertuples()]
        cats = [dict(field=r.field, level=r.category, value=r.value, overall=r.overall_value) for r in category.itertuples()]
        uncertainty = None
        if metrics is not None:
            uncertainty = model.get("cluster_uncertainty", {}).get(str(cluster))
        result["clusters"].append({**size, **named[str(cluster)], "profiles": profiles_data, "categories": cats,
                                   "histograms": {FIELDS[field]: {"bins": h["bins"], "population": h["population"],
                                                                 "cluster": h["clusters"][str(cluster)]} for field, h in hist.items()},
                                   "uncertainty": uncertainty})
    return result, model_figure(name, panel, model, named, explained)


STYLE = """
*{box-sizing:border-box}body{margin:0;background:#edf3f2;color:#19343d;font:16px/1.5 system-ui,sans-serif}
main{margin:auto;max-width:1240px;padding:28px clamp(12px,4vw,42px) 48px}header,section{padding:clamp(16px,3.5vw,33px);border-radius:14px;margin-bottom:20px}
header{background:#123740;color:white}header a{color:#afe7dc}section{background:#fff}h1{font-size:clamp(2.1rem,5vw,3.55rem);margin:0;letter-spacing:-.05em;line-height:1.07}
h2{margin-top:0}h3{margin-bottom:.2rem}.subtle{color:#425f67}.grid{display:grid;grid-template-columns:repeat(auto-fit,minmax(min(340px,100%),1fr));gap:18px}
.card{border:1px solid #ccdedb;border-radius:10px;padding:16px}.card h3{margin-top:0}.pickers{display:flex;gap:14px;flex-wrap:wrap}
label{font-weight:600}select{margin-left:.25rem;font:inherit;padding:.35rem;background:white;border:1px solid #79989d;border-radius:5px;color:#17393f}
img{max-width:100%;height:auto}figure{margin:10px 0}.table-scroll{overflow:auto;max-height:550px}.table-scroll table,table{border-collapse:collapse;width:100%}
td,th{padding:.4rem .55rem;text-align:left;border-bottom:1px solid #dce9e7;font-size:.88rem}th{background:#ecf5f3}summary{cursor:pointer;color:#126f68;font-weight:700}
details{margin:14px 0}a{color:#086963}canvas{display:block;width:100%;height:auto;border:1px solid #dce9e7;border-radius:7px}
.plot-label{margin-top:.4rem}.bars{display:grid;gap:4px}.bar{display:grid;grid-template-columns:4.6rem 1fr 3.3rem;align-items:center;gap:.35rem;font-size:.86rem}
.track{height:.85rem;position:relative;background:#e7efee;border-radius:2px}.track i{position:absolute;inset:0 auto 0 0;background:#0d7871}.track b{position:absolute;top:-2px;bottom:-2px;border-left:2px solid #a14d17}
"""

SCRIPT = """
const payload = JSON.parse(document.querySelector('#payload').textContent);
const $ = id => document.getElementById(id);
const name = () => $('algorithm').value + '_' + $('role').value;
const dot = ['#007b79','#bd4f2d','#345aaa','#9850a0','#6f791d','#a76816','#237389','#705e5a'];
const fmt = (n, d=2) => Number(n).toLocaleString('en-US',{maximumFractionDigits:d});
const pc = n => fmt(100*n,1)+'%';
const safe = value => String(value).replace(/[&<>"']/g, c=>({'&':'&amp;','<':'&lt;','>':'&gt;','"':'&quot;',"'":'&#39;'}[c]));
function scatter(model, selected) {
  const view=$('view').value, c=$('scatter'), ctx=c.getContext('2d'), w=c.width,h=c.height;
  const [xi,yi,xl,yl]=view==='raw'?[1,2,'Lead days','Nights']:view==='common'?[3,4,'PC1','PC2']:[5,6,'PC1','PC2'];
  const centers=view==='model'?model.projection.centers:[];
  const cov=view==='model'?model.projection.covariances:null;
  const x=model.points.map(p=>p[xi]),y=model.points.map(p=>p[yi]);
  centers.forEach((p,i)=>{const s=cov?Math.sqrt(4.60517*cov[i][0][0]):0,t=cov?Math.sqrt(4.60517*cov[i][1][1]):0;x.push(p[0]-s,p[0]+s);y.push(p[1]-t,p[1]+t);});
  const loX=Math.min(...x),hiX=Math.max(...x),loY=Math.min(...y),hiY=Math.max(...y);
  const fx=v=>48+(v-loX)/(hiX-loX||1)*(w-80),fy=v=>h-44-(v-loY)/(hiY-loY||1)*(h-68);
  ctx.clearRect(0,0,w,h);ctx.font='13px system-ui';ctx.lineWidth=1;ctx.strokeStyle='#72959a';ctx.fillStyle='#24484d';
  ctx.beginPath();ctx.moveTo(39,14);ctx.lineTo(39,h-35);ctx.lineTo(w-12,h-35);ctx.stroke();
  [0,.25,.5,.75,1].forEach(t=>{let a=loX+t*(hiX-loX),b=loY+t*(hiY-loY);ctx.fillText(fmt(a,1),fx(a)-7,h-20);ctx.fillText(fmt(b,1),3,fy(b)+4);});
  ctx.fillText(xl,w/2,h-3);ctx.fillText(yl,5,15);
  [false,true].forEach(high=>model.points.forEach(p=>{if((p[0]===selected)!==high)return;ctx.globalAlpha=high?.6:.18;ctx.fillStyle=high?dot[p[0]%dot.length]:'#657778';ctx.beginPath();ctx.arc(fx(p[xi]),fy(p[yi]),high?2.7:1.7,0,2*Math.PI);ctx.fill();}));
  ctx.globalAlpha=1;
  centers.forEach((v,i)=>{
    ctx.lineWidth=i===selected?2.2:1;ctx.strokeStyle=dot[i%dot.length];
    if(cov){const [[a,b],[,d]]=cov[i],s=Math.sqrt(Math.max(0,a)),t=s?b/s:0,u=Math.sqrt(Math.max(0,d-t*t));ctx.beginPath();
      for(let j=0;j<=64;j++){const theta=2*Math.PI*j/64,k=Math.sqrt(4.60517),xx=v[0]+k*s*Math.cos(theta),yy=v[1]+k*(t*Math.cos(theta)+u*Math.sin(theta));if(j)ctx.lineTo(fx(xx),fy(yy));else ctx.moveTo(fx(xx),fy(yy));}ctx.stroke();}
    ctx.beginPath();ctx.moveTo(fx(v[0])-5,fy(v[1])-5);ctx.lineTo(fx(v[0])+5,fy(v[1])+5);ctx.moveTo(fx(v[0])+5,fy(v[1])-5);ctx.lineTo(fx(v[0])-5,fy(v[1])+5);ctx.stroke();
  });
  $('caption').textContent=view==='raw'?'Recorded lead time and nights, with repeated coordinates left in place.':view==='common'?'Common PCA retains '+pc(model.commonVariance)+' of fitting variation.':'Model PCA retains '+pc(model.modelVariance)+' of model-input fitting variation. Crosses show fitted '+(cov?'means. Ellipses enclose 90% under each projected Gaussian.':'centroids.');
}
function update(reset=false){
 const model=payload[name()]; if(reset){$('cluster').replaceChildren(...model.clusters.map(c=>new Option(c.name,c.cluster)));}
 const c=model.clusters.find(v=>v.cluster===Number($('cluster').value))||model.clusters[0];
 $('cluster-name').textContent=c.name; $('cluster-size').textContent=fmt(c.count)+' bookings · '+pc(c.share);
 $('why').textContent=c.why; $('use').textContent=c.use; $('limits').textContent=c.limits;
 const uncertain=c.uncertainty!==null&&c.uncertainty!==undefined?pc(c.uncertainty)+' have maximum responsibility below 0.8 in this cluster.':
   model.uncertainty?pc(model.uncertainty.share_max_probability_below_0_8)+' have maximum responsibility below 0.8 in this model.':'';
 $('uncertainty').textContent=uncertain;
 $('profile').innerHTML='<table><thead><tr><th>Booking measure</th><th>Cluster</th><th>Overall</th></tr></thead><tbody>'+c.profiles.map(r=>'<tr><td>'+safe(r.field)+' · '+safe(r.stat)+'</td><td>'+fmt(r.value)+'</td><td>'+fmt(r.overall)+'</td></tr>').join('')+'</tbody></table>';
 $('category').innerHTML='<table><thead><tr><th>Field and category</th><th>Cluster</th><th>Overall</th></tr></thead><tbody>'+c.categories.map(r=>'<tr><td>'+safe(r.field)+' · '+safe(r.level)+'</td><td>'+pc(r.value)+'</td><td>'+pc(r.overall)+'</td></tr>').join('')+'</tbody></table>';
 const histogram=c.histograms[$('measure').value], a=histogram.cluster.reduce((x,y)=>x+y,0), b=histogram.population.reduce((x,y)=>x+y,0);
 $('histogram').innerHTML=histogram.bins.map((band,i)=>'<div class="bar"><span>'+safe(band)+'</span><span class="track"><i style="width:'+100*histogram.cluster[i]/a+'%"></i><b style="left:'+100*histogram.population[i]/b+'%"></b></span><span>'+pc(histogram.cluster[i]/a)+'</span></div>').join('');
 scatter(model,c.cluster);
}
['algorithm','role'].forEach(id=>$(id).addEventListener('change',()=>update(true)));
['cluster','measure','view'].forEach(id=>$(id).addEventListener('change',()=>update()));
update(true);
"""


def main():
    plt.rcParams.update(SIZING)
    FIGURES.mkdir(parents=True, exist_ok=True)
    results = read_json(OUTPUT / "results.json")
    coverage = read_json(OUTPUT / "coverage.json")
    common = read_json(OUTPUT / "projection.json")["explained_variance"]
    notes = read_json(NAMES)
    search = pd.read_csv(OUTPUT / "search.csv")
    comparison = pd.read_csv(OUTPUT / "comparison.csv")
    stability = pd.DataFrame([dict(row, id=data["id"]) for path in sorted((OUTPUT / "stability").glob("*.json"))
                              for data in [read_json(path)] for row in data["runs"]])
    data, diagrams = {}, []
    for name, model in results.items():
        data[name], diagram = model_data(name, model, notes[name], common)
        diagrams.append(diagram)
    featured = "".join(f'<div class="card"><h3>{ALGORITHMS[m["algorithm"]]}</h3><ul>' + "".join(
        f'<li>{escape(c["name"])} · {c["count"]:,} ({c["share"]:.1%})</li>' for c in data[k]["clusters"]) + "</ul></div>"
        for k, m in results.items() if k.endswith("optimized"))
    compact = comparison.loc[comparison.space.ne("native"), ["model", "scope", "space", "silhouette", "davies_bouldin", "fit_seconds"]]
    study = search[["id", "dimensions", "variance_retained", "k", "occupied", "min_share", "behaviour_reference_silhouette",
                    "mixed_reference_silhouette", "native_silhouette", "native_davies_bouldin", "fit_seconds"]]
    charts = comparison_figures(search, comparison, results) + stability_figure(stability) + uncertainty_picture()
    payload = json.dumps(data, ensure_ascii=False, allow_nan=False, separators=(",", ":")).replace("<", "\\u003c")
    dashboard = f'''<!doctype html><html lang="en"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>City Hotel booking segments</title><style>{STYLE}</style><main>
<header><h1>City Hotel booking segments</h1><p>{coverage['eligible']:,} eligible bookings segmented by both algorithms. {coverage['excluded']:,} records had no positive recorded guest count.</p>
<nav><a href="#explore">Cluster explorer</a> · <a href="#evidence">Experiments and verification</a></nav></header>
<section><h2>What the models found</h2><div class="grid">{featured}</div><details><summary>Cluster size distributions</summary>{population_picture(results, notes)}</details></section>
<section id="explore"><h2>Cluster explorer</h2><div class="pickers">
<label>Algorithm <select id="algorithm"><option value="kmeans">K-Means</option><option value="gmm">Gaussian mixture</option></select></label>
<label>Configuration <select id="role"><option value="optimized">Optimized</option><option value="baseline">Baseline</option></select></label>
<label>Cluster <select id="cluster"></select></label></div>
<h3 id="cluster-name" aria-live="polite"></h3><p id="cluster-size"></p><div class="grid"><div>
<p id="why"></p><p><strong>Practical use.</strong> <span id="use"></span></p><p><strong>Limitations.</strong> <span id="limits"></span> <span id="uncertainty"></span></p>
<div id="profile" class="table-scroll"></div></div><div><label>Plot view <select id="view"><option value="raw">Lead days and nights</option><option value="common">Common PCA</option><option value="model">Model PCA</option></select></label>
<canvas id="scatter" width="610" height="390" aria-label="Booking scatter plot with active cluster highlighted"></canvas><p id="caption" class="subtle"></p></div></div>
<div class="grid"><div><h3>Booking distribution</h3><label>Measure <select id="measure">{''.join(f'<option>{label}</option>' for label in FIELDS.values())}</select></label>
<p class="subtle">Teal bars show the selected cluster. Amber markers show the full eligible cohort.</p><div id="histogram" class="bars"></div></div>
<div><h3>Categorical composition</h3><div id="category" class="table-scroll"></div></div></div></section>
<section id="evidence"><h2>Experiments and verification</h2><p>The reused validation population guided selection. Complete-cohort metrics describe the bookings fitted by the final estimators. The previously frozen test belongs to the review benchmark.</p>
<details><summary>Baseline and optimized scores</summary>{table(compact)}</details><details><summary>Projections, centers and covariances</summary>
<p>Discrete counts, repeated encodings and one-hot category shifts produce bands and overlapping points in PCA. The common view retains {sum(common):.1%} of fitting variation. See the original booking-axis plot and the model-space view for distinct perspectives.</p>{''.join(diagrams)}</details>
<details><summary>Search, stability and GMM uncertainty</summary>{charts}{table(study)}</details>
<p><a href="assignments.csv">Full assignments</a> · <a href="coverage.json">Coverage audit</a> · <a href="comparison.csv">Comparison CSV</a> · <a href="../../../docs/clustering/completion_report.md">Technical report</a></p></section>
<script type="application/json" id="payload">{payload}</script><script>{SCRIPT}</script></main></html>'''
    write_result(OUTPUT / "index.html", lambda f: f.write(dashboard))


if __name__ == "__main__":
    main()
