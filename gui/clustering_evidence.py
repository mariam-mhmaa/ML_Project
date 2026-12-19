"""Read and serve published clustering evidence; never fit or change models."""
import csv
from html import escape
import json
from pathlib import Path

from fastapi import APIRouter, HTTPException
from fastapi.responses import FileResponse, HTMLResponse
from src.clustering.visualizations import COLORS


ROOT = Path(__file__).resolve().parents[1]
COMPLETION = ROOT / "outputs/clustering/completion"
SUPPLEMENT = ROOT / "outputs/clustering/final_investigation"
router = APIRouter()


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def read_table(path):
    """Keep recorded CSV strings exact; the view formats numeric columns."""
    with path.open(encoding="utf-8-sig", newline="") as source:
        return list(csv.DictReader(source))


def evidence_data():
    frozen = read_json(COMPLETION / "freeze.json")
    trials = read_json(SUPPLEMENT / "trials.json")
    approved = frozen["selection"]["optimized"]
    choices = {algorithm: trials[identifier] for algorithm, identifier in approved.items()}
    for algorithm, trial in choices.items():
        if trial["parameters"] != frozen["models"][algorithm + "_optimized"]["parameters"]:
            raise ValueError("Published evidence differs from the approved estimator settings")
    weights = []
    for trial in trials.values():
        if trial["id"] != approved["kmeans"] and "weight_one_factor" not in trial["stages"]:
            continue
        features = {feature["name"]: feature.get("weight", 1) for feature in trial["preprocessing"]["features"]}
        weights.append(dict(id=trial["id"], request=features["TotalOfSpecialRequests"],
                            weekend=features["WeekendRatio"], metrics=trial["metrics"]))
    figures = {
        "Supplementary investigation": [dict(title=row["title"], note=row["caption"],
            path="/outputs/clustering/final_investigation/figures/" + row["file"] + ".png",
            svg="/outputs/clustering/final_investigation/figures/" + row["file"] + ".svg")
            for row in read_json(SUPPLEMENT / "figure_catalog.json")],
        "Original report evidence": [dict(title=path.stem.replace("_", " "),
            note="Original report evidence; see the figure's population and evaluation-space labels.",
            path="/outputs/clustering/report/figures/" + path.name)
            for path in sorted((ROOT / "outputs/clustering/report/figures").glob("*.png"))],
        "Existing temporal review": [dict(title=title,
            note="Retrospective scheduled-arrival review of approved models; not a new independent test.",
            path="/outputs/clustering/robustness_review/" + filename)
            for title, filename in [("Temporal comparisons", "temporal_quality.png"),
                                    ("Seen and unseen input patterns", "seen_unseen_patterns.png")]],
        "Existing cross-algorithm figures": [dict(title=path.stem.replace("_", " "),
            note="Preserved cross-algorithm evidence; see its original fitting-budget and population disclosures.",
            path="/docs/clustering/member5_figures/" + path.name)
            for path in sorted((ROOT / "docs/clustering/member5_figures").glob("*.png"))],
        "Archived baseline references": [dict(title=title,
            note="Historical baseline reference, preserved separately from current final assignments.", path=path)
            for title, path in [("Earlier baseline profile heatmap", "/outputs/clustering/cluster_profile_heatmap.png"),
                ("Archived profile heatmap before shared child imputation", "/outputs/clustering/archive/before_shared_children_median/cluster_profile_heatmap.png")]],
    }
    return dict(
        final_decision="Supplementary investigation complete; original approved models and weights retained.",
        approved=choices,
        population=dict(fit_rows=choices["kmeans"]["fit_rows"],
                        validation_rows=choices["kmeans"]["evaluation_rows"],
                        silhouette_panel_rows=len(frozen["development_protocol"]["validation_panel_ids"])),
        summary=read_json(SUPPLEMENT / "run_summary.json"),
        trials=list(trials.values()), controls=read_table(SUPPLEMENT / "controlled_comparison.csv"),
        weights=weights, stability=read_table(SUPPLEMENT / "stability.csv"),
        cancellations={name: read_table(SUPPLEMENT / "post_fit_descriptions" / filename)
            for name, filename in [("overall", "overall.csv"), ("clusters", "cluster_cancellation.csv"),
                                   ("requests", "requests_cancellation.csv")]},
        figures=figures,
    )


@router.get("/api/clustering/evidence")
def clustering_evidence():
    return evidence_data()


def explorer_data():
    """Join recorded final-cohort aggregates for the small in-page explorer."""
    frozen = read_json(COMPLETION / "freeze.json")
    results = read_json(COMPLETION / "results.json")
    names = read_json(ROOT / "src/clustering/configs/completion_names.json")
    cancellation = {(row["algorithm"], int(row["cluster"])): row for row in
                    read_table(SUPPLEMENT / "post_fit_descriptions/cluster_cancellation.csv")}
    feature_names = {"LeadTime": "Lead time", "TotalNights": "Total nights", "TotalGuests": "Total guests",
                     "TotalOfSpecialRequests": "Total special requests", "WeekendRatio": "Weekend stay ratio"}
    transforms = {"log1p": "Log(1 + value)", "sqrt": "Square root", "identity": "Original value"}
    parameter_names = {
        "kmeans": [("Number of clusters", "n_clusters"), ("Initialization", "init"),
                   ("Number of initializations", "n_init"), ("Algorithm", "algorithm"),
                   ("Maximum iterations", "max_iter"), ("Tolerance", "tol"), ("Random seed", "random_state")],
        "gmm": [("Number of components", "n_components"), ("Covariance type", "covariance_type"),
                ("Regularization", "reg_covar"), ("Number of initializations", "n_init"),
                ("Initialization method", "init_params"), ("Maximum iterations", "max_iter"),
                ("Tolerance", "tol"), ("Random seed", "random_state")],
    }
    display_values = {"k-means++": "K-Means++", "lloyd": "Lloyd", "diag": "Diagonal", "kmeans": "K-Means"}
    models = {}
    for algorithm, title in [("kmeans", "K-Means"), ("gmm", "GMM")]:
        key = algorithm + "_optimized"
        selected = frozen["models"][key]
        result = results[key]
        representation = frozen["development_protocol"]["representations"][selected["representation"]]
        rows = read_table(COMPLETION / "models" / key / "profiles.csv")
        profiles = {(int(row["cluster"]), row["field"], row["statistic"]): float(row["value"])
                    for row in rows if row["assignment"] == "hard" and row["statistic"] in {"mean", "median"}}
        clusters = []
        for size in result["sizes"]:
            cluster = size["cluster"]
            outcome = cancellation[(title, cluster)]
            if int(outcome["bookings"]) != size["count"]:
                raise ValueError("Recorded cluster populations disagree")
            clusters.append(dict(cluster=cluster, name=names[key][str(cluster)]["name"],
                color=COLORS[cluster % len(COLORS)], bookings=size["count"], share=size["share"],
                median_lead_time=profiles[(cluster, "LeadTime", "median")],
                median_nights=profiles[(cluster, "TotalNights", "median")],
                mean_guests=profiles[(cluster, "TotalGuestsObserved", "mean")],
                mean_requests=profiles[(cluster, "TotalOfSpecialRequests", "mean")],
                cancellation_rate=float(outcome["cancellation_rate"])))
        features = []
        for feature in representation["features"]:
            transformation = transforms[feature.get("transform", "identity")]
            if feature.get("scaler") == "standard":
                transformation += ", standardized"
            if feature["name"] == "WeekendRatio":
                transformation = "Weekend nights / total nights"
            features.append(dict(name=feature_names[feature["name"]], transformation=transformation,
                                 weight=feature.get("weight", 1)))
        models[algorithm] = dict(name=title, cluster_count=len(clusters), input_count=len(features),
            silhouette=result["metrics"]["behaviour_reference"]["silhouette"],
            clusters=clusters, features=features,
            parameters=[dict(name=label, value=display_values.get(selected["parameters"][field], selected["parameters"][field]))
                        for label, field in parameter_names[algorithm]])
    panel = read_json(COMPLETION / "projection.json")["common_panel"]
    return dict(bookings=results["kmeans_optimized"]["rows"], silhouette_panel_rows=panel["rows"], models=models)


@router.get("/api/clustering/explorer")
def clustering_explorer():
    return explorer_data()


# Only named published evidence is served. Raw data, development splits, local
# backups and fitted artifacts stay outside these routes.
SUPPLEMENT_FILES = {
    "index.html", "figure_catalog.json", "controlled_comparison.csv", "search.csv", "trials.json",
    "search_coverage.csv", "executions.csv", "stability.csv", "protocol.json",
    "weight_profiles.csv", "weight_partition_changes.csv", "shortlist_profiles.csv",
    "regression_checks.json", "preservation_audit.json", "automated_tests.txt",
    "dashboard_checks.json", "review.md", "file_changes.csv", "candidate_review.json",
    "run_summary.json", "experiment_manifest.json", "inference_example.json",
    "post_fit_descriptions/overall.csv", "post_fit_descriptions/cluster_cancellation.csv",
    "post_fit_descriptions/requests_cancellation.csv", "post_fit_descriptions/requests_by_outcome.csv",
    "post_fit_descriptions/interpretation.json",
}


@router.get("/outputs/clustering/final_investigation/{relative_path:path}")
def supplementary_file(relative_path: str):
    figures = {f"figures/{row['file']}.{extension}" for row in read_json(SUPPLEMENT / "figure_catalog.json")
               for extension in ["png", "svg"]}
    if relative_path not in SUPPLEMENT_FILES | figures:
        raise HTTPException(404, "Published clustering evidence not found")
    return FileResponse(SUPPLEMENT / relative_path)


@router.get("/outputs/clustering/robustness_review/{filename}")
def temporal_file(filename: str):
    if filename not in {"review.md", "verification.json", "temporal_quality.png", "seen_unseen_patterns.png"}:
        raise HTTPException(404, "Published temporal evidence not found")
    return FileResponse(ROOT / "outputs/clustering/robustness_review" / filename)


@router.get("/outputs/clustering/completion/{filename}")
def approved_file(filename: str):
    if filename not in {"coverage.json", "comparison.csv", "assignments.csv"}:
        raise HTTPException(404, "Published approved evidence not found")
    return FileResponse(COMPLETION / filename)


@router.get("/docs/clustering/{filename}")
def discussion_file(filename: str):
    if filename not in {"code_walkthrough.html", "requirements_coverage.md"}:
        raise HTTPException(404, "Published discussion document not found")
    return FileResponse(ROOT / "docs/clustering" / filename)


@router.get("/docs/clustering/member5_figures/{filename}")
def existing_comparison_figure(filename: str):
    folder = ROOT / "docs/clustering/member5_figures"
    if filename not in {path.name for path in folder.glob("*.png")}:
        raise HTTPException(404, "Published comparison figure not found")
    return FileResponse(folder / filename)


@router.get("/outputs/clustering/cluster_profile_heatmap.png")
def earlier_profile_figure():
    return FileResponse(ROOT / "outputs/clustering/cluster_profile_heatmap.png")


@router.get("/outputs/clustering/archive/before_shared_children_median/cluster_profile_heatmap.png")
def archived_profile_figure():
    return FileResponse(ROOT / "outputs/clustering/archive/before_shared_children_median/cluster_profile_heatmap.png")


@router.get("/outputs/clustering/report/")
def original_report_figures():
    pictures = sorted((ROOT / "outputs/clustering/report/figures").glob("*.png"))
    gallery = "".join(f'<figure><a href="figures/{escape(path.name)}"><img loading="lazy" '
                      f'src="figures/{escape(path.name)}" alt="{escape(path.stem)}"></a>'
                      f'<figcaption>{escape(path.stem.replace("_", " "))}</figcaption></figure>' for path in pictures)
    return HTMLResponse('<!doctype html><html lang="en"><meta charset="utf-8">'
        '<meta name="viewport" content="width=device-width,initial-scale=1">'
        '<title>Original clustering figures</title><style>body{font:16px/1.6 system-ui;'
        'max-width:1200px;margin:auto;padding:28px;color:#183c49}img{width:100%;height:auto}'
        'a{color:#007b79}figure{margin:35px 0}</style><h1>Original clustering report figures</h1>'
        '<p><a href="/#segments">Return to the application</a> · Original recorded evidence; '
        'follow each figure’s population and evaluation-space labels.</p>' + gallery + '</html>')
