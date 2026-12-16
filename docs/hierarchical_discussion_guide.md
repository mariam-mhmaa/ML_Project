# Member 5 discussion guide

## A short opening

I studied which hotel bookings have similar characteristics at booking creation. I used eight standardized features and compared 63 ways to group the same 5,000 bookings. The selected two-group cut separates a small repeat-heavy segment. I also kept the four-group baseline because it shows distinct parking and previous cancellation patterns.

## Demo order

1. Open figures/dendrogram.png. Start at the leaves and move upward. Each merge joins two groups. The dashed line crosses two branches. A lower cut can keep more groups.
2. Open model_comparison.csv. Point out the silhouette gain from 0.437 to 0.695 and the worse Davies-Bouldin score. Both rows share a tree, so the same tree runtime is expected.
3. Open cluster_sizes.csv and cluster_profiles.csv. Show that 104 of the 106 bookings in the small segment are repeat guests. This is a description of the sample.
4. Compare both PCA plots. They show the same points with different labels. Only about 41.35% of the variance is visible.
5. Show leakage_audit.csv and the full tuning_results.csv, including rejected cuts.

## Questions to practise

**How does this differ from K-Means?**

K-Means reassigns points to the nearest centre and updates the centres. Agglomeration begins with one group per row and merges irreversibly. Cutting an existing tree lets us explore several values of k.

**What does Ward minimize?**

For groups A and B the increase in within-group squared error equals
nA * nB / (nA + nB) times the squared Euclidean distance between their means.
For sizes 2 and 3 with centres 4 units apart, the increase is 19.2. Ward chooses the smallest available increase. This variance interpretation needs Euclidean geometry.

**Why 63 configurations?**

One Ward option plus three other linkages with two distance metrics gives seven trees. Each has nine cuts from 2 through 10. The 1% size rule left seven eligible cuts. A high score from isolating a few unusual bookings would have limited operational use.

**Why no accuracy or supervised test score?**

We have no correct segment label. Silhouette measures relative separation, Davies-Bouldin compares scatter with distances between centres, and ARI measures agreement after resampling. ARI of 1 here means the compared partitions agreed on the shared rows in three trials. It cannot guarantee the same results in a different hotel.

**Why is the selected group so small?**

A rare repeat indicator becomes influential after scaling. History counts also encode related behaviour. A high silhouette can reward separating that group while merging several useful smaller segments. Compare the four-group cut if the hotel needs parking analysis.

**Can we assign a new booking?**

The tree describes these sampled bookings. Standard hierarchical clustering has no built-in prediction step. For the application we can show saved results. Assigning new bookings would require a separately validated approach.

**What should I avoid claiming?**

Do not equate a 0.695 silhouette with 69.5% accuracy, treat previous cancellations as the current outcome, or compare the score directly to a teammate's score on different rows or scales.
