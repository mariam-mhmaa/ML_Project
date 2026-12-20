"""Build the student walkthrough with a real inference trace for a synthetic booking."""
from html import escape
import json

import numpy as np
import pandas as pd

from src.clustering.common import write_json
from src.clustering.completion import load_descriptive_model, verify_freeze
from src.preprocessing.clustering.population import ROOT


DOCUMENT = ROOT / "docs/clustering/code_walkthrough.html"


def booking_example():
    # Start with the documented demo schema, then supply an invented booking.
    booking = pd.read_csv(ROOT / "outputs/clustering/completion/demo_bookings.csv").iloc[[0]].copy()
    booking.loc[:, ["LeadTime", "StaysInWeekendNights", "StaysInWeekNights", "Adults", "Children", "Babies", "TotalOfSpecialRequests"]] = [30, 1, 2, 2, 0, 0, 1]
    example = dict(description="Synthetic booking: 30 lead days, 3 nights (1 weekend), 2 adults, no children/babies, 1 request",
                   input=booking.to_dict(orient="records")[0], models={})
    for algorithm in ["kmeans", "gmm"]:
        pipeline = load_descriptive_model(algorithm)
        preprocessor = pipeline.named_steps["preprocess"]
        model = pipeline.named_steps["model"]
        values = preprocessor.transform(booking)
        trace = dict(features=list(preprocessor.get_feature_names_out()), transformed=values[0].tolist(),
                     cluster=int(pipeline.predict(booking)[0]))
        if algorithm == "kmeans":
            trace["squared_distances"] = np.square(values[0] - model.cluster_centers_).sum(axis=1).tolist()
            assert int(np.argmin(trace["squared_distances"])) == trace["cluster"]
        else:
            trace["responsibilities"] = pipeline.predict_proba(booking)[0].tolist()
            assert int(np.argmax(trace["responsibilities"])) == trace["cluster"]
        example["models"][algorithm] = trace
    return example


def step(number, title, files, inputs, outputs, explanation, theory):
    links = " · ".join(f'<a href="../../{path}">{escape(path)}</a>' for path in files)
    return f'<section id="step-{number}"><span class="number">{number:02d}</span><h2>{title}</h2><p>{explanation}</p><p><strong>Input:</strong> {inputs}<br><strong>Output:</strong> {outputs}</p><p class="theory"><strong>Theory:</strong> {theory}</p><details><summary>Where this happens in our code</summary><p>{links}</p></details></section>'


def main():
    verify_freeze()
    example = booking_example()
    write_json(ROOT / "outputs/clustering/final_investigation/inference_example.json", example)
    steps = [
        ("Load the recorded bookings", ["src/preprocessing/clustering/population.py", "src/preprocessing/clustering/completion/cohort.py"],
         "The raw H2 CSV and its expected SHA256 fingerprint.", "Booking IDs tied to source rows and allowlisted predictor columns.",
         "Population.open / open_population load the existing development membership. read_descriptive_bookings reads the full descriptive cohort. The feature contract excludes IsCanceled, ADR and reservation status. Cancellation is loaded separately only for the post-fitting description.",
         "Unsupervised learning learns structure without an outcome variable. A stable row ID lets us compare the same observations across models."),
        ("Apply the existing cleaning policy", ["src/preprocessing/clustering/completion/cohort.py", "src/preprocessing/clustering/feature_contract.py", "src/preprocessing/shared.py"],
         "Raw predictor values, including genuine zeros and missing Children markers.", "79,163 eligible descriptive bookings; 167 records with no positive recorded guest count excluded.",
         "Normalize field types and parse missing children explicitly. Keep repeated bookings and zero-night stays. Full-cohort eligibility does not use ADR or cancellation; one booking excluded in the inherited pipeline by ADR is restored for this descriptive cohort. Existing development partitions remain unchanged.",
         "Missing is not the same as zero. A target-dependent exclusion would change the studied population using information outside the clustering inputs."),
        ("Reuse the frozen group partitions", ["src/preprocessing/clustering/population.py"],
         "The inherited 63,329-booking development population and original fifteen-input signatures.", "44,329 fitting; 9,499 validation; 9,501 historical test bookings.",
         "grouping_ids assigns equal original fifteen-input signatures to one group; partition_groups separates whole groups. We reuse those IDs for every current comparison. Fifteen means grouping inputs, not K. Different bookings may share a reduced five- or two-feature vector across partitions; that is not proof of the same booking crossing a split.",
         "A group split limits identical original-signature overlap. It does not establish that fields were measured at booking creation, or make repeatedly used validation independent."),
        ("Engineer interpretable quantities", ["src/preprocessing/clustering/feature_contract.py", "src/preprocessing/clustering/completion/features.py"],
         "Weekday/weekend nights, adults, children, babies, lead time and requests.", "TotalNights, TotalGuests, WeekendRatio and selected representation specifications.",
         "engineer adds weekday and weekend nights; adds adults, training-imputed children and babies; divides weekend nights by total nights, assigning ratio zero for a zero-night stay. completion_features fixes the approved compact and timing representations. Raw component counts are not duplicated in the selected distance.",
         "Feature engineering changes the geometry to represent stay length and party size without double-counting the same source information."),
        ("Fit preprocessing on fitting data only", ["src/preprocessing/clustering/transformers.py"],
         "Fitting predictors and a representation configuration.", "A fitted BookingPreprocessor, plus numeric fitting and validation matrices.",
         "BookingPreprocessor.fit learns the Children median, numeric scaling and any categorical levels from fitting rows. transform reuses those learned values for validation and inference. Lead time and nights use log1p then StandardScaler; requests use square root then StandardScaler; guests use StandardScaler. Weekend ratio stays on its natural 0–1 scale.",
         "Distance methods are scale-sensitive. Logs reduce skew. Learning scaling from validation would leak distribution information into fitting."),
        ("Apply feature weights correctly", ["src/preprocessing/clustering/transformers.py", "src/preprocessing/clustering/completion/features.py"],
         "Transformed numeric coordinates and configured distance weights.", "Compact five-dimensional K-Means coordinates, with requests/weekend multiplied by √0.65.",
         "_fit_field stores factor = sqrt(feature weight × group weight). _transform_field multiplies coordinates by this factor. Thus squared Euclidean distance contains weight × (coordinate difference)². Weekend ratio is not standardized. GMM timing has only the two unweighted standardized log inputs.",
         "Multiplying coordinates by weight itself would square the intended contribution. At 0.65 we retain 65% of the unweighted squared-distance contribution."),
        ("Train controlled baselines", ["src/clustering/common.py", "src/clustering/research/focused_investigation.py"],
         "A original features + original settings; B selected features + those same original settings.", "Two baseline assignments per algorithm on identical validation IDs.",
         "configuration constructs explicit sklearn estimator parameters. fit_model fits KMeans or GaussianMixture and records time and warnings. A/B estimator parameters are identical: K-Means four groups and ten starts; GMM four diagonal components, regularization 0.001 and two starts. Only representation changes between A and B.",
         "Changing one factor gives a controlled comparison: A→B estimates representation effects on common geometry, while B→C isolates subsequent estimator-setting changes."),
        ("Retain the historical feature investigation", ["src/clustering/completion_study.py", "src/preprocessing/clustering/feature_variants.py"],
         "The saved earlier feature and PCA study.", "Existing feature-comparison tables and figures, with selected compact/timing inputs fixed.",
         "The earlier study compares categorical, history, bounded, compact and PCA alternatives. Its evidence remains unchanged. We do not restart selection. Earlier dramatic PCA separation can reflect categories and representation geometry; it is not an accuracy score.",
         "Feature-space choice defines what similarity means. PCA maximizes retained variance rather than booking segmentation usefulness."),
        ("Investigate estimator hyperparameters in stages", ["src/clustering/research/focused_investigation.py"],
         "Fixed selected representations, approved split and common references.", "77 recorded trial roles; search.csv, trials.json and explicit search_coverage.csv.",
         "Investigation.screen checks K-Means 2–10 clusters and GMM 1–8 components × four covariance types. extend checks both K-Means initializations and 1/10/20 starts at K=2/3/4, and four regularizations for four GMM families. Lloyd remains fixed; GMM main-search n_init=3 and kmeans initialization remain fixed. Four one-factor weight controls and one justified interaction complete the search. Matching historical trials are reused only when settings and preprocessing match.",
         "A staged search spends computation on meaningful alternatives without claiming that every Cartesian combination was fitted. One GMM component is a density reference, not a segmentation."),
        ("Evaluate in native and common spaces", ["src/clustering/common.py", "src/clustering/evaluation.py"],
         "Validation labels, native matrices and fixed train-fitted behaviour/mixed reference matrices.", "Silhouette, DBI, CH, cluster sizes, convergence and time; inertia or AIC/BIC/log-likelihood.",
         "Comparison evaluates every candidate on the same 9,499 validation IDs. Silhouette uses the identical 3,000-booking panel; DBI/CH use all validation rows. Native metrics describe the model's own space; common metrics compare models using the same geometry. A one-label result returns unavailable internal metrics. No target labels enter this step.",
         "Silhouette=(b−a)/max(a,b), higher is better. DBI measures relative within/between scatter, lower is better. CH is between/within dispersion adjusted by cluster count, higher is better. Inertia is K-Means fitting SSE. AIC/BIC penalize GMM fitting log-likelihood by parameter count. Compare these objectives only on compatible input representations."),
        ("Check shortlisted repeatability", ["src/clustering/research/focused_investigation.py", "src/clustering/common.py"],
         "Nine shortlisted configurations, seeds 17/31/73 and original fitting groups.", "54 seed/subset agreement records plus original-unit validation profiles.",
         "Investigation.stability compares each prediction against its seed-42 anchor. group_subsample retains 80% of original fitting groups, then relearns preprocessing before fitting. cluster_alignment matches labels by total Jaccard overlap; ARI is inherently insensitive to arbitrary numbering. Approved stability evidence is directly reused where identical.",
         "ARI describes global partition agreement; weakest matched Jaccard detects an unstable small component. Neither is a ground-truth accuracy measure. No strict acceptance threshold is imposed."),
        ("Make an outcome-blind recommendation", ["src/clustering/research/investigation_review.py"],
         "Unsupervised validation metrics, convergence, stability, sizes and booking profiles.", "candidate_review.json and controlled_comparison.csv; no approved configuration changes.",
         "Recommend retaining approved four-group K-Means: more starts add little and coarser counts lose detail. Request weight 1 remains a modestly better-scoring optional alternative. Recommend reviewing two tied GMM components at regularization 0.01: separation and repeatability improve, but BIC/likelihood/behaviour CH favor the approved diagonal model. The eight-component best-BIC solution mostly splits integer night counts and has fragile components.",
         "Selection is a documented trade-off, not a weighted sum of unrelated metrics. Reused validation and small differences do not establish a unique optimum."),
        ("Understand the existing full-cohort fit", ["src/clustering/completion.py"],
         "Previously approved settings, training-fitted preprocessing and all 79,163 eligible bookings.", "Four approved saved pipelines, full assignments and GMM responsibilities.",
         "The existing descriptive() workflow reuses fitting-only preprocessing and fits final estimators to all eligible predictors. A sklearn Pipeline bundles preprocessing with the estimator. load_descriptive_model checks artifact fingerprints before loading trusted local joblib files. This supplement reads those pipelines; it does not refit or replace them. Restoring or publishing new models is a separate approved action.",
         "Full-cohort fitting provides complete descriptive coverage. Metrics on those fitted rows are in-sample descriptions, not independent future-data performance."),
        ("Interpret clusters, then inspect cancellation", ["src/clustering/profiles.py", "src/clustering/research/investigation_outcomes.py"],
         "Approved cluster labels and raw-unit predictors; outcome labels loaded only after the candidate review is written.", "Profiles, sizes and aggregate cancellation rates; no booking-level outcome export.",
         "booking_profiles and _profile_frame interpret lead days, nights, party size and requests. investigation_outcomes joins approved assignments to cancellation by unique raw record number after checking the source snapshot. Eligible cancellation is 41.79%. Zero requests accompany 55.0% cancellation, compared with 22.1% for one. Requests remain included by agreement, with an explicit timing caveat.",
         "Descriptive association is allowed after clustering but cannot justify earlier selection. Requests may accrue later, and cancellation may curtail that opportunity. We cannot infer causality or guarantee booking-creation availability."),
        ("Visualize and infer", ["src/clustering/completion_dashboard.py", "src/clustering/research/investigation_figures.py", "src/clustering/completion.py"],
         "Saved scientific evidence and trusted pipeline inputs.", "Approved interactive explorer, supplementary dashboard, 300-DPI/vector figures and predictions.",
         "The approved explorer retains its cluster controls, projections and distributions. investigation_navigation links this separate supplement without regenerating approved graphs. investigation_figures reads saved tables, never fits estimators. assign uses pipeline.predict and, for GMM, predict_proba; inference reuses preprocessing learned during fitting. Hierarchical comparisons accept aligned booking IDs and reuse common references.",
         "A two-dimensional projection is a view of higher-dimensional geometry. K-Means gives a hard nearest-centroid label; GMM gives responsibilities summing to one under its fitted mixture, not probabilities that a named business group is objectively correct."),
    ]
    sections = "".join(step(i, *content) for i, content in enumerate(steps, 1))
    km = example["models"]["kmeans"]
    gm = example["models"]["gmm"]
    feature_rows = "".join(f"<tr><td>{escape(name)}</td><td>{value:.6f}</td></tr>" for name, value in zip(km["features"], km["transformed"]))
    serialized = escape(json.dumps(example, indent=2, ensure_ascii=False))
    html = f'''<!doctype html><html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>Clustering implementation · discussion walkthrough</title>
<style>body{{font:16px/1.75 system-ui,sans-serif;color:#183c49;background:#f3f7f8;margin:0}}main{{max-width:1100px;margin:auto;padding:35px 5vw 70px}}h1{{font-size:38px;line-height:1.2}}h2{{color:#007b79;line-height:1.3}}a{{color:#007b79}}section,.panel{{background:white;padding:25px;border:1px solid #dce7e9;border-radius:12px;margin:23px 0}}.number{{float:right;font-size:30px;color:#bfd8d6}}.theory{{border-left:3px solid #007b79;padding-left:15px}}pre{{overflow:auto;background:#eef7f6;padding:17px;font-size:13px;line-height:1.6}}table{{border-collapse:collapse;width:100%;font-size:14px}}td,th{{padding:10px;border-bottom:1px solid #dce7e9;text-align:left}}summary{{color:#007b79;cursor:pointer}}.flow{{padding:18px;border-radius:9px;background:#e6f4f1;line-height:2.3}}.grid{{display:grid;grid-template-columns:repeat(auto-fit,minmax(270px,1fr));gap:20px}}.note{{background:#fffaee;border-left:4px solid #c9973c;padding:14px}}@media print{{body{{background:white}}section{{break-inside:avoid}}details{{display:block}}}}</style></head><body><main>
<p style="color:#007b79;letter-spacing:.12em">CITY HOTEL · IMPLEMENTATION WALKTHROUGH</p><h1>From recorded booking to cluster assignment</h1><p>A discussion guide to our actual code. This document describes the approved workflow and the separate parameter supplement; it does not replace the technical report.</p>
<p><a href="../../outputs/clustering/final_investigation/index.html">Supplementary evidence</a> · <a href="../../outputs/clustering/completion/index.html">Approved explorer</a> · <a href="requirements_coverage.md">Requirements checklist</a></p>
<div class="flow">Load → clean → reuse partitions → engineer → fit preprocessing → baseline → historical feature evidence → parameter search → evaluate → stability → review selection → existing full-cohort fit → interpret → visualize / infer</div>
<p class="note">Keep four populations distinct: fitting, reused validation, historical test and full descriptive cohort. The current selected models do not have a newly untouched post-selection test. Original grouping and request-timing uncertainty are separate issues.</p>
<nav><details><summary>Jump to a workflow step</summary><ol>{''.join(f'<li><a href="#step-{i}">{content[0]}</a></li>' for i,content in enumerate(steps,1))}</ol></details></nav>{sections}
<section><h2>K-Means: what the algorithm actually does</h2><ol><li>Choose initial centroids using K-Means++ (or random starts in the investigation).</li><li>Assign each fitting booking to its nearest centroid in the five-input transformed space.</li><li>Move each centroid to the mean of its assigned bookings.</li><li>Repeat Lloyd assignment/update steps until tolerance or iteration limits stop the fit.</li><li>Repeat from multiple starts and retain the lowest fitting inertia.</li></ol><p>Objective: minimize Σᵢ ‖xᵢ − μ<sub>cᵢ</sub>‖². Four centroids give four hard labels. New bookings use the fitted preprocessor and nearest centroid; no retraining is needed.</p><pre>config = configuration("kmeans", "compact", 4, starts=10)
preprocessor = BookingPreprocessor(compact_spec).fit(fitting_bookings)
model, seconds, warnings = fit_model(config, preprocessor.transform(fitting_bookings))
validation_labels = model.predict(preprocessor.transform(validation_bookings))</pre><p>Names in this explanatory snippet correspond to the actual helper functions; compact_spec comes from the recorded representation specification.</p></section>
<section><h2>GMM: a different model of similarity</h2><ol><li>Initialize component means and responsibilities using the retained kmeans initialization.</li><li>E-step: compute each booking's responsibility for each component.</li><li>M-step: update mixture weights, means and covariance parameters.</li><li>Repeat until the change in the average lower bound meets tolerance or the iteration budget ends.</li><li>Keep the best lower bound among three starts in the main search.</li></ol><p>Density: p(x)=Σₖ πₖ N(x | μₖ, Σₖ). Responsibilities use Bayes' rule: rᵢₖ = πₖN(xᵢ|μₖ,Σₖ) / ΣⱼπⱼN(xᵢ|μⱼ,Σⱼ).</p><p><strong>Diagonal:</strong> separate variance per coordinate and component; no within-component correlation. <strong>Full:</strong> each component has its own covariance matrix. <strong>Tied:</strong> components share one full covariance matrix. <strong>Spherical:</strong> each component uses a single variance across coordinates. Regularization adds a small positive value to covariance diagonals for numerical stability.</p><p>A continuous Gaussian mixture approximates transformed discrete stay lengths. More narrow components can improve likelihood/BIC by capturing count peaks without yielding useful behavioural segments.</p><pre>pipeline = load_descriptive_model("gmm")
cluster = pipeline.predict(bookings)
responsibilities = pipeline.predict_proba(bookings)</pre><p>The pipeline currently loads the approved two-component diagonal model, not the proposed tied candidate.</p></section>
<section><h2>One synthetic booking, with actual saved-model outputs</h2><p>{escape(example['description'])}. Thus TotalNights=3, TotalGuests=2 and WeekendRatio=1/3. All numbers below come from the existing trusted full-cohort pipelines; the example is not a retrieved customer record.</p><div class="grid"><div><h3>K-Means inputs after preprocessing</h3><table><thead><tr><th>Output coordinate</th><th>Value</th></tr></thead><tbody>{feature_rows}</tbody></table></div><div><h3>Assignments and membership</h3><p>K-Means squared distances to IDs 0–3: <strong>{', '.join(f'{v:.4f}' for v in km['squared_distances'])}</strong>. The smallest distance gives cluster <strong>{km['cluster']}</strong>.</p><p>GMM two-input coordinates: <strong>{', '.join(f'{v:.6f}' for v in gm['transformed'])}</strong>. Responsibilities for IDs 0–1: <strong>{', '.join(f'{v:.6f}' for v in gm['responsibilities'])}</strong>. The largest gives cluster <strong>{gm['cluster']}</strong>.</p><p>IDs belong to each saved model independently. A high GMM responsibility expresses confidence under this mixture, not an external truth label.</p></div></div><details><summary>Full input and numerical trace</summary><pre>{serialized}</pre></details></section>
<section><h2>Readability and safeguards: what changed</h2><p>The supplement reuses the existing fit_model, Comparison, feature transformer and writers instead of creating competing training/evaluation implementations. Its entry points separate search, outcome-blind review, post-fitting outcome description and rendering. This separation is small and directly protects the scientific order of operations.</p><p>An idempotent navigation helper adds the supplement without rebuilding approved figures or altering the explorer's embedded data and JavaScript. The freeze enforces the data files and the files that define the frozen models (selection, search results and stability evidence). It records Python source fingerprints for reference only, so the code can be reorganised and commented without breaking anything. The check that matters is python -m src.clustering.completion restore: it refits every frozen pipeline and fails unless all 79,163 labels and GMM probabilities match the published assignments. load_descriptive_model still checks the saved model files before loading them.</p><p>Stable row IDs, fitting-only preprocessing, fixed panels, atomic result writes and assignment checks remain essential. They detect changed inputs and prevent accidental mixing of development and full-cohort evidence. Supplementary code uses descriptive helpers and explicit stages rather than duplicating these mechanisms.</p></section>
<section><h2>Reproduce the supplementary evidence</h2><p>Use the existing pinned environment from the repository root. On Windows the local interpreter is <code>.venv/Scripts/python.exe</code>; the commands below assume that environment is activated. These commands write the separate final_investigation directory. They do not approve or replace models.</p><pre>python -m src.clustering.research.focused_investigation screen
python -m src.clustering.research.focused_investigation extend
python -m src.clustering.research.focused_investigation weight-profiles
# Reuse the recorded shortlisted IDs, including the documented weight interaction:
python -m src.clustering.research.investigation_reproduce
python -m src.clustering.research.investigation_review
python -m src.clustering.research.investigation_outcomes
python -m src.clustering.research.investigation_figures
python -m src.clustering.research.investigation_walkthrough
python -m src.clustering.research.investigation_navigation
python -m unittest discover -s tests -v</pre><p>When trials.json already exists, matching trials resume from the saved results. A clean reproduction executes the recorded interaction before the nine-candidate stability stage. Timings can vary; numerical provenance and IDs must agree. The GMM main-search seed is 42 and thread limit is two.</p><p>Safe inference entry point: <code>python -m src.clustering.completion assign --algorithm gmm --input outputs/clustering/completion/demo_bookings.csv</code>. The GUI can be launched with <code>python main.py</code> when its local dependencies/artifacts are present. Do not run freeze/full/restore as part of this review: those are model-publication/rebuilding operations.</p></section>
</main></body></html>'''
    DOCUMENT.parent.mkdir(parents=True, exist_ok=True)
    DOCUMENT.write_text(html, encoding="utf-8", newline="\n")
    print(DOCUMENT)


if __name__ == "__main__":
    main()
