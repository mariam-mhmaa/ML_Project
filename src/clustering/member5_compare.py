"""Member 5. Run python -m src.clustering.member5_compare."""
import json
from time import perf_counter
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.cluster.hierarchy import linkage, cut_tree, dendrogram
from scipy.spatial.distance import cdist
from sklearn.decomposition import PCA
from threadpoolctl import threadpool_limits
from . import completion as c
from .final_cli import align_labels

OUT = c.OUTPUT.parent / "member5"
BASE = "compact ward euclidean 4"


def extend(x, fit_x, labels, metric):
    # L1 minimizes distance at coordinate medians, squared L2 at means.
    center = np.median if metric == "cityblock" else np.mean
    prototypes = [center(fit_x[labels == i], axis=0) for i in range(labels.max()+1)]
    return cdist(x, prototypes, metric).argmin(axis=1)


def plot(tree, x, labels, role):
    if tree is not None:
        fig, ax = plt.subplots(figsize=(11, 4))
        dendrogram(tree, truncate_mode="lastp", p=24, ax=ax, leaf_rotation=65)
        ax.set(xlabel="Branch (number of sampled bookings)", ylabel="Merge distance", title=role.title()+" tree")
        fig.tight_layout()
        fig.savefig(OUT / (role+"_tree.png"))
        plt.close(fig)
    pca = PCA(n_components=2).fit(x)
    fig, ax = plt.subplots(figsize=(8, 4))
    for i in np.unique(labels):
        xy = pca.transform(x[labels == i])
        ax.scatter(*xy.T, label=str(i), alpha=.45, s=9)
    ax.legend(title="Group")
    ax.set(xlabel="PC1", ylabel="PC2", title=f"{role.title()} sample • {pca.explained_variance_ratio_.sum():.1%} variance shown")
    fig.tight_layout()
    fig.savefig(OUT / (role+"_pca.png"))
    plt.close(fig)


def run():
    frozen = c.verify_freeze()
    protocol = frozen["development_protocol"]
    pop = c.open_population()
    fit = pop.load_development("fit")
    val = pop.load_development("validation")
    sample = fit.sample(n=5000, random_state=42)
    assert not fit.index.intersection(val.index).size
    OUT.mkdir(exist_ok=True)
    refs = {k:c.BookingPreprocessor(v).fit(fit) for k,v in protocol["references"].items()}
    ev = c.Comparison(val, refs, "validation")
    trials, candidates = [], {}
    for rep in ("compact", "timing"):
        prep = c.BookingPreprocessor(protocol["representations"][rep]).fit(fit)
        x, v = map(np.asarray, (prep.transform(sample), prep.transform(val)))
        for method, metric in (("ward","euclidean"), ("average","euclidean"), ("average","cityblock")):
            start = perf_counter()
            tree = linkage(x, method, metric)
            elapsed = perf_counter()-start
            for k, labels in enumerate(cut_tree(tree, n_clusters=[2,3,4,5,6]).T, 2):
                key = f"{rep} {method} {metric} {k}"
                y = pd.Series(extend(v,x,labels,metric), index=val.index, name="cluster")
                share = np.bincount(y, minlength=k).min()/len(y)
                scores = ev.evaluate(y) if share > 0 else {}
                row = dict(configuration=key, fit_seconds=elapsed, min_share=share,
                           eligible=share>=.01, k=k)
                for space, values in scores.items():
                    row.update({space+"_"+m:z for m,z in values.items()})
                if scores:
                    row.update(silhouette=min(a["silhouette"] for a in scores.values()),
                               davies_bouldin=max(a["davies_bouldin"] for a in scores.values()))
                trials.append(row)
                candidates[key] = (prep,x,tree,labels,y,row)
            print(rep,method,metric,flush=True)
    best = max((r for r in trials if r["eligible"]),key=lambda r:(r["silhouette"],-r["davies_bouldin"],-r["k"]))
    print(best,flush=True)
    pd.DataFrame(trials).to_csv(OUT/"search.csv",index=False)
    table = pd.read_csv(c.OUTPUT/"comparison.csv")
    table["k"] = table.model.map({n:m["k"] for n,m in frozen["models"].items()})
    table["fit_rows"] = np.where(table.scope=="reused_validation",len(fit),table.rows)
    table = table.to_dict("records")
    raw = c.read_descriptive_bookings(c.ROOT,frozen["protected_sources"][c.RAW])[0]
    full = c.Comparison(raw,refs,"complete_descriptive")
    profile = c._profile_frame(raw)
    profiles = []
    for role,key in (("baseline",BASE),("optimized",best["configuration"])):
        prep,x,tree,labels,y,row = candidates[key]
        plot(tree,x,labels,role)
        matrix = np.asarray(prep.transform(raw))
        z = pd.Series(extend(matrix,x,labels,key.split()[2]), index=raw.index, name="cluster")
        z.loc[sample.index] = labels
        np.testing.assert_array_equal(z.loc[val.index],y)
        for group, data in profile.groupby(z):
            profiles.append(dict(role=role,cluster=group,count=len(data),share=len(data)/len(raw),
                **data[list(c.VISUAL_FIELDS)].mean().to_dict()))
        for scope, evaluation, pred, features in (("reused_validation",ev,y,np.asarray(prep.transform(val))),
                                                 ("complete_descriptive_in_sample",full,z,matrix)):
            path = OUT / f"{role}_{scope}.csv"
            pred.rename_axis("booking_id").to_csv(path)
            aligned = align_labels(pd.read_csv(path),evaluation.raw.index)
            metrics = evaluation.evaluate(aligned)
            metrics["native"] = c.scores(features,aligned,aligned.index,(scope,"native"),evaluation.panel)
            for space, values in metrics.items():
                table.append(dict(model="hierarchical_"+role,configuration=key,scope=scope,space=space,
                    rows=len(pred),fit_seconds=row["fit_seconds"],fit_rows=len(sample),k=row["k"],**values))
    pd.DataFrame(profiles).to_csv(OUT/"profiles.csv",index=False)
    pd.DataFrame(table).to_csv(OUT/"comparison.csv",index=False)
    (OUT/"panels.json").write_text(json.dumps(dict(validation=ev.panel_metadata,complete=full.panel_metadata),indent=2))


if __name__ == "__main__":
    with threadpool_limits(1):
        run()
