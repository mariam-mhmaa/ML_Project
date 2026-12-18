# Hierarchical clustering of City Hotel bookings

### Abstract

This study evaluates whether hierarchical clustering can identify useful booking segments in the City Hotel dataset. Thirty configurations were evaluated on 9,499 validation bookings. The selected model used average linkage, Euclidean distance and five booking features. A comparison with K-Means and a Gaussian mixture model (GMM) used identical evaluation records and two shared feature representations.

Across 79,163 eligible bookings, the hierarchy achieved the highest silhouette and lowest Davies–Bouldin index in both representations. It isolated 3,427 bookings with larger parties on average, but placed 95.67% of bookings in one group. K-Means retained more detail for service planning, while the GMM quantified uncertainty in booking timing.

### 1    Objective and scope

The analysis examined whether the additional information in party size, service requests and weekend stays improved segmentation over a model based on booking lead time and length of stay alone. The unit of analysis was a reservation. A guest could contribute multiple reservations, so the reported proportions describe bookings rather than individual customers.

### 1.1    Study population

The H2 file from the Hotel Booking Demand dataset (António et al., 2019) contained 79,330 City Hotel reservations. The analysis excluded 167 records without a positive recorded guest count. The clustering cohort retained one record excluded from supervised preprocessing for an extreme room rate because price was outside the clustering feature set.

The development partition supplied 44,329 records for preprocessing and sampling. A separate set of 9,499 bookings informed model selection. The full eligible cohort was used for descriptive analysis after selection. Neither comparison constitutes an independent clustering test.

### 1.2    Contribution

Member 5 implemented the hierarchical analysis, evaluated the three methods on common reference features and developed the application. Member 4 provided the K-Means and GMM experiments, shared scoring procedures and cluster explorer. The supervised models and their evaluation results were supplied by the team.

## 2    Hierarchical clustering methodology

### 2.1    Feature representation

A booking made 120 days ahead for a family of four can resemble a two-person reservation in timing but differ substantially in service needs. The experiment therefore compared a timing-only representation with a richer five-feature representation.

### Table 1. Input variables and transformations

| Booking input | Preparation and purpose |
| --- | --- |
| Lead time and total nights | Sum week and weekend nights for stay length. Apply log(1 + value) to both timing variables and standardize each to reduce the influence of long tails. |
| Total guests | Add adults, children and babies. Fill missing child counts with the development median before computing the total. Standardize party size. |
| Special requests | Take the square root, standardize and multiply by 0.65 so large counts exert less influence. |
| Weekend share | Divide weekend nights by total nights for positive stays. Weight the fraction by 0.65 to keep it secondary to timing and party size. |

All five features are numeric. The timing-only model uses lead time and total nights. Both representations use transformations fitted on the same 44,329 development bookings. Scaling prevents a quantity measured in hundreds of days from dominating counts of a few guests.

- **Example.** Two adults and two children staying five weeknights and two weekend nights give four guests, seven total nights and a weekend share of 2 ÷ 7, or 28.6%. The fitted transformations then place these values on the same scale as the training bookings.

### 2.2    Sampling strategy

The algorithm begins with one booking per group. It repeatedly merges two groups until one tree remains. A tree for 79,163 bookings involves about 3.13 billion pairwise distances. A uniform draw of 5,000 fitting rows without replacement reduces this to 12.5 million. Seed 42 makes the draw repeatable, although it can miss rare patterns.

### 2.3    Linkage and distance measures

- **Ward linkage.** Ward’s method merges the pair that adds the least variation around the group means. The five-feature baseline used Euclidean distance and four groups to provide a multi-group reference.

- **Average linkage.** Average linkage merges the pair with the smallest average distance across all pairs of members in the two groups. Euclidean distance measures straight-line separation. Manhattan distance adds absolute differences across features. Ward was paired only with Euclidean distance because it depends on squared Euclidean variation.

## 3    Parameter optimization and selection

The search required solutions that separated bookings across two common reference representations. The behavioural representation captures booking characteristics, while the mixed representation adds categorical information. Section 6 defines the scoring protocol.

Six trees were built from two feature sets and three linkage–distance combinations. Each tree was cut at two, three, four, five and six groups. The selected five-feature model used average linkage and Euclidean distance. The search evaluated 30 candidate configurations without rebuilding the same tree for each cut.

### 3.1    Assignment outside the fitted sample

Agglomerative clustering has no built-in prediction step for new rows. To evaluate all 9,499 validation bookings without adding them to the tree, each fitted group was represented by a typical point in the transformed feature space.

- The Euclidean models used group means. The Manhattan trials used coordinate-wise medians. These choices minimize squared Euclidean and absolute deviations, respectively.

- Each new booking received the label of its closest representative. The 5,000 sampled bookings retained their original tree labels. This extension can differ from rebuilding the hierarchy with new observations.

### 3.2    Selection criterion and results

![Figure 1](member5_figures/selection.png)

*Figure 1. Each point shows the lower silhouette across the behavioural and mixed views. Hollow points failed the minimum group-size rule. The highest eligible point is the two-group average-linkage tree on five features.*

A candidate qualified only if each group contained at least 1% of validation bookings. This rejected eight of 30 configurations. Among the remaining 22, selection maximized the lower of the two silhouettes to avoid choosing a model that worked well in only one view.

Average linkage with Euclidean distance scored 0.3832 and 0.2038 at two groups. The lower score, 0.2038, exceeded 0.1810 at three groups and 0.0305 at four. Ties would favor a lower worst Davies–Bouldin index, then fewer groups.

## 4    Hierarchical structure and visualization

Figure 2 shows the final merges of the fitted tree. Figure 3 uses principal component analysis (PCA) to display the same sample in two dimensions. Both figures represent the development sample of 5,000 bookings.

![Figure 2](../../outputs/clustering/member5/optimized_tree.png)

*Figure 2. The final 24 branches of the selected tree. Parentheses show how many sampled bookings lie below a collapsed branch. The vertical axis measures average linkage distance.*

In Figure 2, branches that merge at low heights represent more similar groups. The final join connects the two groups retained by the selected cut. The validation search determined the number of groups before interpreting the diagram.

![Figure 3](../../outputs/clustering/member5/optimized_pca.png)

*Figure 3. Principal component analysis (PCA) of the 5,000 fitted bookings. The two axes retain 63.1% of the variance in the five transformed inputs. The colours show the original tree assignments.*

The diagonal bands are consistent with repeated combinations of discrete counts and continuous features. Bookings that overlap here can still differ along the omitted dimensions. PCA served only to visualize the model. The tree used all five transformed features.

## 5    Baseline and optimized cluster profiles

The four-group Ward baseline distinguished reservations by timing, party size and requests. The selected model emphasized party size and requests. Because both the linkage and the cut changed, the two-group result cannot be obtained simply by combining rows from the baseline table.

![Figure 4](member5_figures/shares.png)

*Figure 4. Each bar covers the same 79,163 bookings. Segments follow the row order below. Colours indicate position within each bar. A group number has meaning only within its own configuration.*

### Table 2. Cluster means in original units

| Model and group | Bookings | Lead days | Nights | Guests | Requests |
| --- | --- | --- | --- | --- | --- |
| Ward 0 · Early, few requests | 33,258 | 159.73 | 3.17 | 1.83 | 0.00 |
| Ward 1 · Short stays | 17,420 | 21.05 | 1.59 | 1.51 | 0.48 |
| Ward 2 · More requests | 18,976 | 114.48 | 3.68 | 1.94 | 1.36 |
| Ward 3 · Larger parties | 9,509 | 89.11 | 3.40 | 3.22 | 0.96 |
| Avg. 0 · Main group | 75,736 | 112.70 | 2.99 | 1.88 | 0.52 |
| Avg. 1 · Larger parties | 3,427 | 47.69 | 2.66 | 3.57 | 1.06 |

The last four columns are means. Guest counts reflect observed values. A displayed mean of 0.00 requests is rounded. The group labels summarize observed characteristics and were assigned after fitting.

### 5.1    Operational interpretation

Bookings in the smaller group were made about 65 days closer to arrival and included roughly twice as many requests. Staff could review room capacity and requests together for these bookings. The averages describe tendencies. They do not imply that every reservation in this group has four guests.

For routine planning, the baseline retains useful detail. Its short-stay group averaged 1.59 nights, whereas the group with more requests averaged 3.68. The two-group model largely loses this distinction. A high separation score alone cannot tell the hotel which segmentation to use.

## 6    Comparison design and validation

The comparison addressed two questions. First, did optimization improve each method relative to its own baseline? Second, when all methods were assessed on the same reservations, which grouping was most useful for a particular hotel decision? The answers depend on both the scoring measure and the booking characteristics used to calculate distances.

### 6.1    Differences between the six configurations

- **K-Means.** The baseline grouped bookings using a mixture of numeric, historical and categorical features. The selected model retained four centres but used only the five numeric features in Table 1. Both used K-Means++ with ten initializations. The compact representation preserved a distinct larger-party group while excluding categories from fitting.

- **Gaussian mixture model.** The baseline fitted four diagonal Gaussian components to five numerical inputs. The selected model fitted two diagonal components to standardized log lead time and stay length. Covariance regularization increased from 0.001 to 0.005 and initializations from two to three. The resulting probabilities describe timing patterns.

- **Hierarchical clustering.** Both configurations used the same five-feature sample and Euclidean distance. The baseline cut a Ward tree into four groups. The selected model cut an average-linkage tree into two. A change in the scores therefore reflects both the merge rule and the number of groups.

### 6.2    Controls for a fair comparison

Each method was allowed to use its own fitting representation. The resulting group labels were then attached to two common representations of the same bookings. This prevents a method from receiving a scoring advantage simply because it was evaluated in a more favourable feature space.

- The behavioural view contains lead time, total nights, weekend share, party size, special requests, presence of children and a parking request indicator.

- The mixed view adds market segment, customer type, reserved room type and meal plan. It tests whether behaviour-based groups remain distinct when categorical differences also count.

The scoring transformations were fitted on 44,329 development records. Booking IDs were checked for uniqueness and coverage before labels were aligned. The fixed silhouette samples used seed 42. Each population had its own sample, shared across all six configurations and both views.

## 6.3    Validation results for 9,499 bookings

Member 4’s approved K-Means and GMM validation results were retained. Both used 44,329 fitting rows. The hierarchy used 5,000 of those rows and assigned validation bookings by nearest centroid. Validation informed model selection, so these results describe development performance.

- Silhouette compares each booking with its own group and the nearest alternative. Higher values indicate clearer separation. All six configurations used the same 3,000 validation IDs for this calculation.

- Davies–Bouldin (DB) measures group spread relative to separation. Lower is better. Calinski–Harabasz (CH) compares between-group and within-group variation. Higher is better. Both used all 9,499 bookings.

### Table 3. Behavioural features

| Model and version | Groups | Fit (s) | Silhouette ↑ | DB ↓ | CH ↑ |
| --- | --- | --- | --- | --- | --- |
| K-Means baseline | 4 | 0.692 | 0.0553 | 3.040 | 1,173.6 |
| K-Means optimized | 4 | 0.337 | 0.1989 | 1.738 | 1,807.5 |
| GMM baseline | 4 | 1.248 | 0.1530 | 2.202 | 1,163.6 |
| GMM optimized | 2 | 0.166 | 0.2970 | 1.605 | 2,273.4 |
| Hierarchy baseline | 4 | 0.753 | 0.1846 | 1.748 | 1,678.9 |
| Hierarchy optimized | 2 | 0.799 | 0.3832 | 1.513 | 810.1 |

### Table 4. Mixed features

| Model and version | Groups | Fit (s) | Silhouette ↑ | DB ↓ | CH ↑ |
| --- | --- | --- | --- | --- | --- |
| K-Means baseline | 4 | 0.692 | 0.0450 | 3.369 | 784.7 |
| K-Means optimized | 4 | 0.337 | 0.1008 | 2.528 | 798.2 |
| GMM baseline | 4 | 1.248 | 0.0573 | 3.310 | 525.2 |
| GMM optimized | 2 | 0.166 | 0.1317 | 2.697 | 820.8 |
| Hierarchy baseline | 4 | 0.753 | 0.0931 | 2.583 | 750.6 |
| Hierarchy optimized | 2 | 0.799 | 0.2038 | 1.997 | 400.2 |

Shading marks the best value for each quality measure. Fit times exclude preprocessing and assignment. The same fit appears in both tables. Hardware differences and the smaller tree sample limit runtime comparisons.

The selected hierarchy led both views on silhouette and DB. GMM led on CH. In the mixed view, K-Means had lower DB than GMM despite a lower silhouette. The two metrics capture different aspects of separation.

## 7    Full-cohort results for 79,163 bookings

K-Means and GMM were refitted on all eligible bookings after selection. The hierarchy retained its sample tree. The 5,000 original labels were preserved and the other 74,163 bookings received nearest-centroid assignments. Preprocessing parameters remained fixed.

### Table 5. Behavioural features

| Model and version | Groups | Fit (s) | Silhouette ↑ | DB ↓ | CH ↑ |
| --- | --- | --- | --- | --- | --- |
| K-Means baseline | 4 | 0.686 | 0.0768 | 4.216 | 10,991.1 |
| K-Means optimized | 4 | 0.237 | 0.2089 | 1.711 | 16,807.4 |
| GMM baseline | 4 | 1.134 | 0.1267 | 2.341 | 8,855.6 |
| GMM optimized | 2 | 0.318 | 0.2830 | 1.555 | 22,295.5 |
| Hierarchy baseline | 4 | 0.753 | 0.1927 | 1.730 | 15,332.6 |
| Hierarchy optimized | 2 | 0.799 | 0.3659 | 1.488 | 6,586.2 |

### Table 6. Mixed features

| Model and version | Groups | Fit (s) | Silhouette ↑ | DB ↓ | CH ↑ |
| --- | --- | --- | --- | --- | --- |
| K-Means baseline | 4 | 0.686 | 0.0581 | 4.213 | 6,639.0 |
| K-Means optimized | 4 | 0.237 | 0.1009 | 2.473 | 7,157.2 |
| GMM baseline | 4 | 1.134 | 0.0512 | 3.954 | 4,586.3 |
| GMM optimized | 2 | 0.318 | 0.1274 | 2.662 | 7,956.8 |
| Hierarchy baseline | 4 | 0.753 | 0.0890 | 2.555 | 6,662.0 |
| Hierarchy optimized | 2 | 0.799 | 0.1921 | 1.988 | 3,256.2 |

### 7.1    Consistency across populations and features

The leading methods remained the same as in validation. For the optimized hierarchy, behavioural silhouette changed from 0.3832 to 0.3659 and mixed silhouette from 0.2038 to 0.1921. Because the full population includes development bookings, these differences cannot be interpreted as independent test errors.

All three optimized silhouettes were lower in the mixed view. The hierarchy still led at 0.1921, followed by GMM at 0.1274 and K-Means at 0.1009. The modest values indicate overlap once category differences are included. The profiles therefore describe tendencies rather than sharply separated customer types.

CH depends on the number of evaluated records. Its magnitude should be compared within one table. The larger full-cohort CH values alone do not establish better performance than on validation.

## 7.2    Effect of optimization on each method

All three methods improved on silhouette and Davies–Bouldin after tuning. Each pair of bars shows how one method changed. A longer bar is better on the left and a shorter bar is better on the right.

![Figure 5](member5_figures/tuning_effect.png)

*Figure 5. Baseline and optimized scores for behavioural features. Silhouette uses the same 3,000 bookings for every method. Davies–Bouldin uses all 79,163 bookings.*

- **K-Means.** Silhouette increased from 0.0768 to 0.2089. DB fell from 4.216 to 1.711. Since the number of groups stayed at four, the improvement is associated with the change in representation.

- **GMM.** Behavioural silhouette rose from 0.1267 to 0.2830. DB declined from 2.341 to 1.555 and CH more than doubled. Both timing groups contain substantial shares of bookings. The model captures a broad timing distinction even though it excludes party size and special requests from fitting.

- **Hierarchy.** Silhouette rose from 0.1927 to 0.3659 and DB fell from 1.730 to 1.488. CH declined from 15,333 to 6,586. In the mixed view, CH also fell, from 6,662 to 3,256. The selected cut improved the criteria used for selection while sacrificing detail within the majority group.

### Why the measures favour different methods

Silhouette evaluates distances around individual bookings. DB focuses on how close each group is to its most similar neighbour relative to its spread. CH measures the dispersion explained by the entire partition, adjusted for group count. A small, distinctive group can separate well while leaving substantial variation inside the remaining group. The hierarchy’s results are consistent with that pattern.

## 7.3    Which optimized method performed best?

Hierarchical clustering produced the clearest separation on two measures in both feature views. GMM led on the third measure. Table 7 compares the selected models directly on the same 79,163 bookings.

### Table 7. Optimized methods on behavioural features

| Model and version | Groups | Fit (s) | Silhouette ↑ | DB ↓ | CH ↑ |
| --- | --- | --- | --- | --- | --- |
| K-Means | 4 | 0.237 | 0.2089 | 1.711 | 16,807.4 |
| GMM | 2 | 0.318 | 0.2830 | 1.555 | 22,295.5 |
| Hierarchical | 2 | 0.799 | 0.3659 | 1.488 | 6,586.2 |

The hierarchy had the highest silhouette (0.3659) and lowest Davies–Bouldin index (1.488). GMM explained more variation relative to the spread inside its groups, giving it the highest Calinski–Harabasz score (22,295.5).

### 7.4    What the groups mean for the hotel

- **Room capacity — Hierarchical clustering.** The smaller group contained 3,427 bookings (4.33%). They averaged 3.57 guests and 1.06 requests, compared with 1.88 guests and 0.52 requests in the main group. Staff could use this shortlist to check bedding and requests. The large remaining group hides differences between stays.

- **Service planning — K-Means.** Four groups offered more detail. For example, 35,047 advance bookings with few requests were distinct from 20,211 longer stays with requests. This distinction could help staff plan service across different types of stay.

- **Booking timing — GMM.** Median lead times were 109 days for advance bookings and six days for near-arrival bookings. Membership probabilities show when a booking falls between the two patterns. Appendix E compares individual bookings across all three methods.

### Conclusion

For identifying a distinct larger-party segment, the two-group hierarchy was the strongest choice on silhouette and Davies–Bouldin. K-Means retained more detail for service planning, while GMM captured uncertainty about timing. The methods used different inputs and fitting samples, so the scores reflect the complete procedures. Fit time alone cannot establish which algorithm is fastest.

## 8    Application design and integration

The interface connects the team’s saved experiments and fitted models to one booking form. The browser and desktop launchers open the same HTML, CSS and JavaScript interface. FastAPI handles the prediction requests locally. Both modes require the configured Python environment. Desktop mode also uses Microsoft Edge.

### 8.1    Single-reservation inference

- **Input validation.** The form accepts one booking without a CSV. The server checks dates, guest counts and stay length, derives the calendar fields and creates one row containing 23 predictors.

- **Model inference.** The regression and classification pipelines apply their own fitted preprocessing and Random Forests. The application loads them at startup, so changing an input does not retrain either model.

- **Displayed results.** The result includes a nightly rate, cancellation decision and estimated probability. K-Means and GMM supply live segments. The hierarchy is available through the clustering analysis and comparison views.

![Figure 6](member5_figures/booking.png)

*Figure 6. The example booking returns €115.88 per night and a 48.5% cancellation probability. Increasing only the lead time from 30 to 180 days changed the estimates to €99.36 and 50.5%.*

The change crosses the classifier’s decision boundary. The two probabilities are still close to 50%, so neither decision is especially certain. This demonstration shows how the model responds to an input. It does not establish a causal effect or measure accuracy.

## 9    Evaluation, limitations and conclusions

### 9.1    Supervised evaluation

The team selected tuned Random Forests using five-fold cross-validation (CV) before evaluating the reserved test rows. The application presents these final test scores separately from the development rankings.

### Table 8. Performance of the selected Random Forest models

| Task | Selection criterion | Reserved test performance |
| --- | --- | --- |
| Room rate (ADR) | Lowest CV RMSE, €15.00 | 15,773 bookings. RMSE €14.71, mean absolute error €8.05 and R² 0.857. |
| Cancellation | Highest CV F1, 0.8186 | 15,833 bookings. F1 0.8165, accuracy 85.1% and ROC-AUC 0.9341. |

The rate model missed the actual nightly rate by €8.05 on average in absolute terms. F1 balances precision and recall for canceled bookings. Neither supervised score measures clustering quality.

### 9.2    Leakage audit and limitations

- ADR, cancellation outcomes and final reservation status were excluded from the clustering inputs. No target labels were used to choose the linkage, distance or group count.

- Development rows supplied scaling and imputation parameters. Validation rows informed selection. Full-cohort assignments were used for description only and did not feed back into supervised model selection.

- The 5,000-row sample limits memory use but may miss uncommon profiles. The nearest-mean extension can assign a booking differently from a newly fitted tree. A second sample would help assess stability.

### 9.3    Conclusion

The two-group hierarchy was most useful for identifying a small segment with larger parties and more requests. Its strong separation scores did not establish that it was the best method for every operational task. Four-group K-Means preserved differences in stay length, while GMM membership probabilities captured ambiguity in the timing of reservations. These findings describe existing bookings. Their effect on hotel operations would require separate evaluation.

### Reference

António, N., de Almeida, A., & Nunes, L. (2019). Hotel booking demand datasets. Data in Brief, 22, 41–49. https://doi.org/10.1016/j.dib.2018.11.126

## Appendix A    Implementation and file locations

The main experiment is implemented in src/clustering/member5_compare.py. The code imports shared tools from completion.py under the short name c. A call such as c.open_population() therefore uses the team’s existing booking split.

### A.1    Population and sample selection

**[src/clustering/member5_compare.py](../../src/clustering/member5_compare.py#L47) · 47–57**

run() checks the approved configuration, loads the fitting and validation records, then draws 5,000 rows from the fitting records. Line 54 checks that the fitting and validation IDs do not overlap.

**[src/clustering/common.py](../../src/clustering/common.py#L92) · 92–97**

open_population() provides access to the shared split. Reusing it prevents a new random partition from making one algorithm look better simply because it received easier bookings.

### A.2    Candidate generation and selection

**[src/clustering/member5_compare.py](../../src/clustering/member5_compare.py#L59) · 59–83**

The outer loop changes the inputs. The next loop changes how groups merge. linkage() builds a tree and cut_tree() reads five group counts from it. The code scores each cut on the validation bookings and saves every trial in search.csv.

- **Configuration identifiers.** In compact average euclidean 2, compact means five features, average is the merge rule, euclidean is the distance and 2 is the number of groups. The baseline is set on line 17 as compact ward euclidean 4.

### A.3    Comparison outputs

**[src/clustering/member5_compare.py](../../src/clustering/member5_compare.py#L84) · 84–114**

The script reads Member 4’s scores from outputs/clustering/completion/comparison.csv, adds the hierarchy results and writes a separate combined file. It keeps the original results intact.

The outputs/clustering/member5/ directory contains search.csv for model selection, profiles.csv for cluster interpretation and comparison.csv for the comparison across methods.

### A.4    Variable definitions

x holds the 5,000 transformed sample rows. v holds the transformed validation rows. labels records the sample’s tree groups. y stores the validation assignments and z stores all 79,163 assignments. Here y is a group assigned by the method, not a known target.

## Appendix B    Validation assignment example

Validation booking h2-6796f5b9b2b9e728-000730 was made on the arrival day. Two adults and a baby were booked for two weeknights, with no weekend nights and two special requests. This booking was outside the 5,000 rows used to build the tree.

### B.1    Feature construction

**[src/preprocessing/clustering/feature_contract.py](../../src/preprocessing/clustering/feature_contract.py#L130) · 130–144**

engineer() adds weeknights and weekend nights, counts guests and computes the weekend fraction. This stay gives two nights, three guests and zero weekend share.

**[src/preprocessing/clustering/transformers.py](../../src/preprocessing/clustering/transformers.py#L192) · 192–259**

BookingPreprocessor.fit() learns values such as the median and scaling parameters from the fitting rows. transform() reuses those values for this booking. A negative transformed lead time means the booking is below the fitted average on the log scale.

### Table B1. Transformation of the validation booking

| Feature | Booking value | Transformed value |
| --- | --- | --- |
| Lead time | 0 days | −2.570 |
| Stay length | 2 + 0 = 2 nights | −0.500 |
| Party size | 2 + 0 + 1 = 3 guests | 1.659 |
| Special requests | 2 requests | 1.343 |
| Weekend share | 0 ÷ 2 = 0 | 0.000 |

### B.2    Distance calculation

**[src/clustering/member5_compare.py](../../src/clustering/member5_compare.py#L20) · 20–24**

extend() computes the mean of each fitted group in this five-dimensional space. cdist() measures the distance from the booking to both means. argmin() returns the position of the smaller distance.

- **Result.** The distance to group 0 was 3.418. The distance to group 1 was 1.868. The smaller distance placed this booking in group 1, the larger-party segment. These numbers are distances, not probabilities.

### B.3    Assignment verification

The record ending in 000730 appears in optimized_reused_validation.csv with cluster label 1. In baseline_reused_validation.csv the same ID has cluster 3. Each tree numbers its own groups. The identifiers are nominal and have no ordinal meaning.

**[src/clustering/common.py](../../src/clustering/common.py#L158) · 158–166**

align_labels() checks coverage and uniqueness, then restores the expected ID order. A shuffled CSV cannot silently attach a group to the wrong booking.

## Appendix C    Application architecture

There are two separate paths through the application. Opening a chart reads saved experimental results. Clicking Predict booking sends one reservation to fitted models. This separation keeps the demonstration fast and prevents a page refresh from changing the experiment.

### C.1    Presentation of stored results

**[gui/build.py](../../gui/build.py#L25) · 25–128**

build() reads the experiment outputs, writes the report data into gui/reports.js and copies the hierarchy images into gui/hierarchy/. The monthly dataset summaries go into gui/months.js. The builder refreshes the displayed results after an experiment changes.

**[gui/results.js](../../gui/results.js#L75) · 75–130**

tuning() displays the trials and segments() filters the clustering tables by population and scoring space. The supervised comparisons are displayed by models() in gui/models.js, lines 167–188.

- **Example of data provenance.** In outputs/clustering/member5/comparison.csv, find hierarchical_optimized, scope complete_descriptive_in_sample and space behaviour_reference. The silhouette of 0.365941… appears as 0.3659 under Clustering → Comparison → Booking behaviour.

### C.2    Live inference

**[prepare_gui.py](../../prepare_gui.py#L22) · 22–60**

leaders() reads the validation rankings. fit() prepares each selected pipeline, saves it in artifacts/gui/ and verifies that reloading preserves predictions. This is a preparation step, separate from application startup.

**[gui/booking.js](../../gui/booking.js#L67) · 67–98**

The submit handler collects the form fields and sends them to /api/predict. It displays the response. The status check makes sure both supervised pipelines are available.

**[main.py](../../main.py#L68) · 68–125**

load_models() and lifespan() load the saved artifacts. predict() calls booking() on lines 32–65 to validate and transform the form into a row. It returns the two supervised estimates and, when available, K-Means and GMM segments.

To investigate a discrepancy, check the submitted fields first, then booking() and the saved model versions. Editing a comparison table cannot change a live estimate.

## Appendix D    Reproducibility and verification

### D.1    Environment and execution order

Windows users can run City Hotel - Setup (optional).cmd once with 64-bit Python 3.13. The manual commands below assume an activated environment in the repository root. The raw H2 file, development split and approved team outputs must be available.

`python -m pip install -r requirements.txt`

`python prepare_gui.py`

`python -m src.clustering.completion restore`

`python -m src.clustering.member5_compare`

`python gui/build.py`

`python -m unittest discover -s tests`

**[tests/test_member5_comparison.py](../../tests/test_member5_comparison.py#L10) · 10–30**

The tests check scoring panels, preserve Member 4’s results and match each validation assignment to its full-cohort row. The integration run passed 69 tests, including prediction checks in tests/test_hotel_gui.py.

### D.2    Configuration and scoring checks

**[src/clustering/member5_compare.py](../../src/clustering/member5_compare.py#L59) · 59–61**

The compact and timing specifications are stored under development_protocol → representations in outputs/clustering/completion/freeze.json.

**[src/clustering/member5_compare.py](../../src/clustering/member5_compare.py#L69) · 69–83**

min_share measures the smallest group. The silhouette column holds the lower score across the two views. Line 81 chooses the best eligible row, which is saved with the other trials in search.csv.

**[src/clustering/member5_compare.py](../../src/clustering/member5_compare.py#L27) · 27–44**

plot() draws the last 24 branches of the fitted tree and projects the same sample onto two PCA axes. The selected figures are saved as optimized_tree.png and optimized_pca.png in outputs/clustering/member5/.

**[src/clustering/member5_compare.py](../../src/clustering/member5_compare.py#L95) · 95–101**

The code restores the sampled rows’ tree labels, checks the validation assignments and groups original booking values by label. The final four columns are means from profiles.csv. A displayed 0.00 is rounded.

**[src/clustering/common.py](../../src/clustering/common.py#L106) · 106–123**

Comparison fixes the scoring rows and reference features. evaluate() scores each set of labels against those same distances.

## Appendix E    Agreement on individual bookings

Aggregate scores cannot establish whether two models assign the same reservations to similar profiles. The optimized assignment files were joined by booking ID, with exactly one record per model for each of the 79,163 bookings. The comparison below uses interpreted profiles because cluster numbers have no shared meaning across models.

### Table E1. K-Means profiles within each hierarchy group

| K-Means profile | Main group | Larger parties | Total |
| --- | --- | --- | --- |
| Longer stays with requests | 20,211 | 0 | 20,211 |
| Larger parties | 6,252 | 3,110 | 9,362 |
| Short-notice short stays | 14,226 | 317 | 14,543 |
| Advance, few requests | 35,047 | 0 | 35,047 |
| Total | 75,736 | 3,427 | 79,163 |

Of the 3,427 bookings in the hierarchy’s smaller group, K-Means also placed 3,110 in its larger-party group (90.75%). In the reverse direction, only 3,110 of the 9,362 K-Means larger-party bookings (33.22%) entered the hierarchy’s smaller group. The hierarchy therefore identified a narrower group. Neither assignment is a ground-truth label.

### Timing patterns within the two hierarchy groups

![Figure E1](member5_figures/timing_overlap.png)

*Figure E1. Optimized GMM assignments by hierarchy group. Percentages use each bar’s own total. The displayed component is the one with the highest membership probability.*

GMM placed 53.92% of the smaller group in the near-arrival component, compared with 22.33% of the main group. The difference of 31.59 percentage points supports the lead-time pattern in Table 2. Both models use lead time, so this overlap is descriptive evidence rather than independent confirmation.

GMM assigned 60,402 bookings to advance arrivals and 18,761 to near-arrival bookings. For 11,198 bookings (14.15%), the highest membership probability was below 0.80. A single group label conceals that uncertainty.

## Supporting files

- [All 30 trials](../../outputs/clustering/member5/search.csv) · [Profiles](../../outputs/clustering/member5/profiles.csv) · [Common panels](../../outputs/clustering/member5/panels.json) · [All scores, including native views](../../outputs/clustering/member5/comparison.csv)
- [Baseline tree](../../outputs/clustering/member5/baseline_tree.png) · [Baseline PCA](../../outputs/clustering/member5/baseline_pca.png) · [Member 4 methodology](report.md) · [Course checklist](report.md#course-requirements)
- [Regression test results](../../outputs/evaluation/supervised/regression/test_results.csv) · [Classification test results](../../outputs/evaluation/supervised/classification/test_results.csv) · [Demo guide](../gui_discussion_guide.md)
