"""Member 5. Run python -m src.clustering.member5_compare."""
import json
from time import perf_counter
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
#linkage builds the tree, cut_tree gives us the groups and dendrogram draws the tree
from scipy.cluster.hierarchy import linkage, cut_tree, dendrogram
from scipy.spatial.distance import cdist
from sklearn.decomposition import PCA
from threadpoolctl import threadpool_limits
#We use c to call the functions we share with Member 4
from . import completion as c
from .common import align_labels

#We save our results in member5 so we keep Member 4's files as they are
OUT = c.OUTPUT.parent / "member5"
#We start with 4 groups using Ward and Euclidean distance
BASE = "compact ward euclidean 4"


#--- Which group should a new booking join? ---
#We only built the tree using 5,000 bookings so we need a way to group the rest
def extend(x, fit_x, labels, metric):
    #fit_x contains the 5,000 bookings and labels tells us which group each one joined
    #x contains the bookings we still want to assign
    #To find a group's center we use the median for Manhattan (cityblock) and the mean for Euclidean
    center = np.median if metric == "cityblock" else np.mean
    #labels == i picks only the bookings in group i
    #axis=0 works down each column so we get a separate value for guests, nights, etc.
    #If our labels are 0 and 1 we add 1 to the largest label so we loop twice
    #prototypes stores one center for each group
    prototypes = [center(fit_x[labels == i], axis=0) for i in range(labels.max()+1)]
    #cdist measures how far each booking is from each center
    #argmin(axis=1) gives us the group number with the shortest distance for each booking
    #Example: distances [3.418, 1.868] give us group 1 because the second distance is smaller
    return cdist(x, prototypes, metric).argmin(axis=1)


#--- Draw the groups we found ---
def plot(tree, x, labels, role):
    if tree is not None:
        fig, ax = plt.subplots(figsize=(11, 4))
        #The height where two branches join tells us how far apart the groups were when they merged
        #We show 24 branches to make the tree easier to read. We still choose the number of groups separately
        dendrogram(tree, truncate_mode="lastp", p=24, ax=ax, leaf_rotation=65)
        ax.set(xlabel="Branch (number of sampled bookings)", ylabel="Merge distance", title=role.title()+" tree")
        fig.tight_layout()
        #Output: baseline_tree.png and optimized_tree.png
        fig.savefig(OUT / (role+"_tree.png"))
        plt.close(fig)
    #--- Show each booking as a dot ---
    #We already grouped the bookings. PCA just gives us 2 coordinates so we can draw them
    pca = PCA(n_components=2).fit(x)
    fig, ax = plt.subplots(figsize=(8, 4))
    #We draw each group in a different colour
    for i in np.unique(labels):
        xy = pca.transform(x[labels == i])
        #xy.T separates the horizontal and vertical coordinates and alpha makes the dots partly transparent
        ax.scatter(*xy.T, label=str(i), alpha=.45, s=9)
    ax.legend(title="Group")
    #The percentage tells us how much of the variation we can see in this 2D picture
    ax.set(xlabel="PC1", ylabel="PC2", title=f"{role.title()} sample • {pca.explained_variance_ratio_.sum():.1%} variance shown")
    fig.tight_layout()
    #Output: baseline_pca.png and optimized_pca.png
    fig.savefig(OUT / (role+"_pca.png"))
    plt.close(fig)


#--- Get the bookings we need ---
def run():
    #We check that we're using the settings agreed on with Member 4
    frozen = c.verify_freeze()
    protocol = frozen["development_protocol"]
    pop = c.open_population()
    #fit contains 44,329 training bookings
    fit = pop.load_development("fit")
    #val contains 9,499 separate bookings we use to compare settings
    val = pop.load_development("validation")
    #--- Pick the bookings for the tree ---
    #Comparing every pair takes a lot of memory so we pick 5,000 from the training bookings
    #Using 42 lets us pick the same sample again
    sample = fit.sample(n=5000, random_state=42)
    #We check that no booking ID appears in both training and validation
    assert not fit.index.intersection(val.index).size
    OUT.mkdir(exist_ok=True)
    #--- How we compare the 3 algorithms fairly ---
    #We score all 3 using the same booking details, once with behaviour alone and once with categories added
    refs = {k:c.BookingPreprocessor(v).fit(fit) for k,v in protocol["references"].items()}
    #We use the same 3,000 validation bookings for every silhouette score
    ev = c.Comparison(val, refs, "validation")
    #trials stores the scores and candidates keeps the trees and groups so we can use them again
    trials, candidates = [], {}
    #--- Which booking details should we use to build the tree? ---
    #Compact uses lead time, nights, guests, special requests and the fraction of nights spent on weekends
    #Timing only uses lead time and nights
    for rep in ("compact", "timing"):
        #We use the training bookings to work out how to scale each feature
        prep = c.BookingPreprocessor(protocol["representations"][rep]).fit(fit)
        #We apply the same steps to our sample (x) and validation bookings (v)
        x, v = map(np.asarray, (prep.transform(sample), prep.transform(val)))
        #--- Which two groups do we join next? ---
        #Ward picks the pair that increases the spread inside the groups the least
        #Average linkage picks the pair with the smallest average distance between their bookings
        #We try Euclidean and Manhattan with average linkage. Ward needs Euclidean
        for method, metric in (("ward","euclidean"), ("average","euclidean"), ("average","cityblock")):
            start = perf_counter()
            #Each booking starts in its own group and linkage joins two groups at a time
            tree = linkage(x, method, metric)
            #We time how long it takes to build the tree
            elapsed = perf_counter()-start
            #--- Try 2, 3, 4, 5 and 6 groups using the same tree ---
            #We get 30 trials from 2 sets of features x 3 ways to build the tree x 5 group counts
            #.T lets us read one set of labels at a time and enumerate starts counting at 2
            for k, labels in enumerate(cut_tree(tree, n_clusters=[2,3,4,5,6]).T, 2):
                key = f"{rep} {method} {metric} {k}"
                #We pass v as the new bookings and x as the sample in extend(v, x, labels, metric)
                #y stores the group we picked for each validation booking
                y = pd.Series(extend(v,x,labels,metric), index=val.index, name="cluster")
                #--- Are any of the groups too small? ---
                #bincount counts the bookings in each group and min picks the smallest count
                #We divide by 9,499 to find the share of validation bookings in that group
                share = np.bincount(y, minlength=k).min()/len(y)
                #We skip scoring if a group is empty
                scores = ev.evaluate(y) if share > 0 else {}
                row = dict(configuration=key, fit_seconds=elapsed, min_share=share,
                           #We need at least 1% in every group so the smallest group needs at least 95 bookings
                           eligible=share>=.01, k=k)
                for space, values in scores.items():
                    #We save both scores for each measure so we can see what changed when we added categories
                    row.update({space+"_"+m:z for m,z in values.items()})
                if scores:
                    #We keep the lower silhouette of the two for ranking, e.g. 0.38 and 0.20 give us 0.20
                    row.update(silhouette=min(a["silhouette"] for a in scores.values()),
                               #Lower Davies-Bouldin is better so we keep the higher one as the less favourable score
                               davies_bouldin=max(a["davies_bouldin"] for a in scores.values()))
                trials.append(row)
                candidates[key] = (prep,x,tree,labels,y,row)
            print(rep,method,metric,flush=True)
    #--- Which settings worked best? ---
    #We compare the lower silhouette from each trial that passed the 1% rule and pick the highest
    #If two trials tie we prefer lower Davies-Bouldin, then fewer groups
    best = max((r for r in trials if r["eligible"]),key=lambda r:(r["silhouette"],-r["davies_bouldin"],-r["k"]))
    print(best,flush=True)
    #Output: search.csv includes all 30 trials even if a group was too small
    pd.DataFrame(trials).to_csv(OUT/"search.csv",index=False)
    #--- Add Member 4's K-Means and GMM scores ---
    table = pd.read_csv(c.OUTPUT/"comparison.csv")
    table["k"] = table.model.map({n:m["k"] for n,m in frozen["models"].items()})
    #fit_rows counts the bookings used to build the model. rows counts the bookings we scored
    table["fit_rows"] = np.where(table.scope=="reused_validation",len(fit),table.rows)
    table = table.to_dict("records")
    #--- Group all 79,163 bookings ---
    #We already chose our settings. These bookings include the ones we used earlier so this isn't a new test
    raw = c.read_descriptive_bookings(c.ROOT,frozen["protected_sources"][c.RAW])[0]
    full = c.Comparison(raw,refs,"complete_descriptive")
    profile = c._profile_frame(raw)
    profiles = []
    #We do this twice, once for the original 4 groups and once for the 2 groups we chose
    for role,key in (("baseline",BASE),("optimized",best["configuration"])):
        prep,x,tree,labels,y,row = candidates[key]
        plot(tree,x,labels,role)
        #We use the same preprocessing we learned earlier
        matrix = np.asarray(prep.transform(raw))
        #key.split()[2] gives us the distance to use, e.g. euclidean in compact average euclidean 2
        #z holds our estimated group for every booking
        z = pd.Series(extend(matrix,x,labels,key.split()[2]), index=raw.index, name="cluster")
        #The closest center can give a different answer so we put back the tree's own labels for the 5,000
        z.loc[sample.index] = labels
        #We check that the validation bookings still have the same labels as before
        np.testing.assert_array_equal(z.loc[val.index],y)
        #--- What makes each group different? ---
        #We compare the average lead time, nights, guests and requests in each group
        for group, data in profile.groupby(z):
            profiles.append(dict(role=role,cluster=group,count=len(data),share=len(data)/len(raw),
                **data[list(c.VISUAL_FIELDS)].mean().to_dict()))
        #--- Save and score the groups ---
        #We score the 9,499 validation bookings and the full 79,163 separately
        for scope, evaluation, pred, features in (("reused_validation",ev,y,np.asarray(prep.transform(val))),
                                                 ("complete_descriptive_in_sample",full,z,matrix)):
            path = OUT / f"{role}_{scope}.csv"
            #Output: Each version gets 2 CSV files listing booking IDs and their group numbers
            pred.rename_axis("booking_id").to_csv(path)
            #We match by booking ID so a different row order won't mix up the bookings
            aligned = align_labels(pd.read_csv(path),evaluation.raw.index)
            #We compare all 3 methods using the same bookings and the same features
            metrics = evaluation.evaluate(aligned)
            #Native means we score a model using its own features so we avoid ranking different models by this score
            metrics["native"] = c.scores(features,aligned,aligned.index,(scope,"native"),evaluation.panel)
            for space, values in metrics.items():
                table.append(dict(model="hierarchical_"+role,configuration=key,scope=scope,space=space,
                    rows=len(pred),fit_seconds=row["fit_seconds"],fit_rows=len(sample),k=row["k"],**values))
    #Output: profiles.csv shows the size and averages of each group
    pd.DataFrame(profiles).to_csv(OUT/"profiles.csv",index=False)
    #Output: comparison.csv puts the baseline and optimized scores for all 3 methods together
    pd.DataFrame(table).to_csv(OUT/"comparison.csv",index=False)
    #Output: panels.json records which scoring samples we used
    (OUT/"panels.json").write_text(json.dumps(dict(validation=ev.panel_metadata,complete=full.panel_metadata),indent=2))


if __name__ == "__main__":
    #We limit the maths libraries to one thread while this runs
    with threadpool_limits(1):
        run()
