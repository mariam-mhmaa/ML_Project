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

## 6    Validation results for 9,499 bookings

All six configurations were evaluated on the same validation bookings. K-Means and GMM retained their approved settings. No additional tuning of either model was performed during integration.

### 6.1    Common evaluation protocol

Each table scores the same booking IDs using one definition of distance. The behavioural view includes lead time, nights, weekend share, party size, requests, children and parking. The mixed view adds market segment, customer type, room type and meal.

- Silhouette compares each booking with its own group and the closest alternative. Higher is better. All methods used the same 3,000 sampled validation IDs.

- Davies–Bouldin (DB) compares group spread with separation. Lower is better. Calinski–Harabasz (CH) compares between-group and within-group variation. Higher is better. Both used all 9,499 validation bookings.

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

Shading indicates the best score in each column. Fit rows total 44,329 for K-Means and GMM and 5,000 for the hierarchy. Times exclude preprocessing and assignment.

## 7    Full-cohort results for 79,163 bookings

After selection, K-Means and GMM were refitted on all eligible bookings. The hierarchy retained its 5,000-row tree and assigned the rest by nearest mean. Preprocessing remained fitted on the 44,329 development rows. These are descriptive results under different fitting budgets.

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

### 7.1    Interpretation of the comparison

The hierarchy improved its behavioural silhouette from 0.1927 to 0.3659 and reduced DB from 1.730 to 1.488. Yet CH fell from 15,333 to 6,586. The selected partition separates a small, distinctive group while leaving considerable variation within the majority. The same trade-off appears in the mixed view.

- **Capacity checks.** The hierarchy leads on silhouette and DB in both views. It highlights the smaller group, but describes the remaining 95.7% with a single label.

- **Service planning.** Optimized K-Means keeps four groups using the five numeric inputs. It distinguishes longer stays with requests, larger parties, short-notice short stays and advance bookings with few requests.

- **Timing uncertainty.** The optimized GMM uses lead time and nights to distinguish advance and near-arrival bookings. It leads on CH in both views. About 14.15% of bookings have maximum membership below 0.8, so a hard label alone hides uncertainty.

## 8    Application design and integration

The interface connects the team’s saved experiments and fitted models to one booking form. The browser and desktop launchers open the same HTML, CSS and JavaScript interface. FastAPI handles the prediction requests locally. Both modes require the configured Python environment. Desktop mode also uses Microsoft Edge.

### 8.1    Single-reservation inference

- **Input validation.** The form accepts one booking without a CSV. The server checks dates, guest counts and stay length, derives the calendar fields and creates one row containing 23 predictors.

- **Model inference.** The regression and classification pipelines apply their own fitted preprocessing and Random Forests. The application loads them at startup, so changing an input does not retrain either model.

- **Displayed results.** The result includes a nightly rate, cancellation decision and estimated probability. K-Means and GMM supply live segments. The hierarchy is available through the clustering analysis and comparison views.

![Figure 5](member5_figures/booking.png)

*Figure 5. The example booking returns €115.88 per night and a 48.5% cancellation probability. Increasing only the lead time from 30 to 180 days changed the estimates to €99.36 and 50.5%.*

The change crosses the classifier’s decision boundary. The two probabilities are still close to 50%, so neither decision is especially certain. This demonstration shows how the model responds to an input. It does not establish a causal effect or measure accuracy.

## 9    Evaluation, limitations and conclusions

### 9.1    Supervised evaluation

The team selected tuned Random Forests using five-fold cross-validation (CV) before evaluating the reserved test rows. The application presents these final test scores separately from the development rankings.

### Table 7. Performance of the selected Random Forest models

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

**[gui/build.py](../../gui/build.py#L25) · 25–73**

build() reads the experiment outputs, writes the report data into gui/reports.js and copies the hierarchy images into gui/hierarchy/. The monthly dataset summaries go into gui/months.js. The builder refreshes the displayed results after an experiment changes.

**[gui/results.js](../../gui/results.js#L75) · 75–152**

models() shows the supervised scores, tuning() displays the trials and segments() switches between the clustering views. The page filters rows by population and scoring space. It does not calculate new scores.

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

## Supporting files

- [All 30 trials](../../outputs/clustering/member5/search.csv) · [Profiles](../../outputs/clustering/member5/profiles.csv) · [Common panels](../../outputs/clustering/member5/panels.json) · [All scores, including native views](../../outputs/clustering/member5/comparison.csv)
- [Baseline tree](../../outputs/clustering/member5/baseline_tree.png) · [Baseline PCA](../../outputs/clustering/member5/baseline_pca.png) · [Member 4 methodology](report.md) · [Course checklist](report.md#course-requirements)
- [Regression test results](../../outputs/evaluation/supervised/regression/test_results.csv) · [Classification test results](../../outputs/evaluation/supervised/classification/test_results.csv) · [Demo guide](../gui_discussion_guide.md)
