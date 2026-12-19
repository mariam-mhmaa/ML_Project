"""Write outcome-blind review recommendations and controlled comparison tables."""
import pandas as pd

from src.clustering.common import read_json, write_csv, write_json
from src.clustering.research.focused_investigation import OUTPUT


APPROVED_KMEANS = "kmeans-compact-4-lloyd-10"
APPROVED_GMM = "gmm-timing-2-diag-0.005-3"
PROPOSED_GMM = "gmm-timing-2-tied-0.01-3"


def controlled_comparisons(trials):
    """A→B changes features; B→C changes estimator settings only."""
    configurations = {
        "K-Means": [
            ("A · original baseline", "kmeans-mixed-4-lloyd-10"),
            ("B · selected features, baseline settings", "kmeans-same-feature-baseline"),
            ("C · retain approved settings", APPROVED_KMEANS),
            ("Alternative · twenty starts", "kmeans-compact-4-lloyd-20"),
        ],
        "GMM": [
            ("A · original baseline", "gmm-numeric-4-diag-0.001-2"),
            ("B · selected features, baseline settings", "gmm-same-feature-baseline"),
            ("C · currently approved", APPROVED_GMM),
            ("C · proposed for review", PROPOSED_GMM),
        ],
    }
    rows = []
    for algorithm, choices in configurations.items():
        for role, identifier in choices:
            trial = trials[identifier]
            for space in ["behaviour_reference", "mixed_reference", "native"]:
                rows.append(dict(
                    algorithm=algorithm, role=role, id=identifier, space=space,
                    dimensions=trial["dimensions"], k=trial["k"],
                    **trial["metrics"][space], fit_seconds=trial["fit_seconds"],
                    origin=trial["origin"], parameters=str(trial["parameters"]),
                    inertia=trial.get("inertia"), aic=trial.get("aic"), bic=trial.get("bic"),
                    validation_log_likelihood=trial.get("evaluation_log_likelihood"),
                ))
    return pd.DataFrame(rows)


def main():
    trials = read_json(OUTPUT / "trials.json")
    stability = pd.read_csv(OUTPUT / "stability.csv")
    write_csv(OUTPUT / "controlled_comparison.csv", controlled_comparisons(trials))
    review = dict(
        stage="Outcome-blind model-selection review; awaiting user decision",
        approved_models_replaced=False, supervised_outcomes_consulted=False,
        kmeans=dict(
            approved=APPROVED_KMEANS, recommendation="Retain the four-group model and ten starts",
            reasoning=[
                "Two groups have higher common Silhouette but collapse party and service distinctions and are less stable under fitting-group subsampling.",
                "Four groups retain a large-party segment, a request-bearing segment, a zero-request segment and a short-lead segment.",
                "Twenty starts improve behaviour Silhouette by only about 0.00021; the four-group profiles are nearly identical. Keeping ten is defensible after systematic optimization.",
                "A request weight of 1 improves behaviour Silhouette modestly (about 0.0044). It remains a credible optional alternative, not a demonstrated universal optimum.",
                "The agreed request weight of 0.65 can be retained for continuity. Its superiority over weight 1 is not established by these results.",
            ],
            optional_weight_candidate="kmeans-compact-4-lloyd-20-TotalOfSpecialRequests-1",
        ),
        gmm=dict(
            approved=APPROVED_GMM, proposed=PROPOSED_GMM,
            recommendation="Recommend reviewing the two-component tied-covariance model at regularization 0.01",
            reasoning=[
                "Both common Silhouettes and common Davies–Bouldin indices improve, with two intelligible lead-time regimes.",
                "The smallest component contains 14.2% of validation bookings, versus 20.0% for approved diagonal covariance; its mean lead time is 4.3 versus 7.6 days.",
                "Seed ARI is 1.0; the weakest fitting-subset ARI is 0.9863. These support repeatability without defining a pass/fail threshold.",
                "Behaviour Calinski–Harabasz, BIC and validation log-likelihood favor the approved diagonal model over this tied candidate. The recommendation prioritizes interpretable segmentation, not density fit alone.",
                "The best-BIC eight-component model mostly isolates integer stay lengths and zero-lead bookings. Its common Silhouettes are near zero/negative and some matched components have zero Jaccard under perturbation, despite high overall ARI.",
                "Regularization 0.01 has only a small advantage over 0.005 within tied covariance. Reused validation cannot establish a uniquely optimal setting.",
            ],
        ),
        evidence_limits=[
            "All supplementary selection scores reuse the existing validation set. They are not fresh independent test performance.",
            "Original fifteen-feature grouping prevents identical original input signatures crossing development partitions; it does not prevent different bookings sharing a reduced-feature vector.",
            "Repeated reduced vectors are not themselves proof of leaked booking IDs. Recorded input timing remains unresolved; requests may be added later.",
            "No temporal study of the new tied-covariance candidate was conducted. Existing temporal evidence applies to the approved models only.",
            "Full-cohort assignments and post-fitting outcome summaries are descriptive, not generalization estimates.",
        ],
        stability_minima=stability.groupby(["id", "kind"])[["ari", "min_jaccard"]].min().reset_index().to_dict(orient="records"),
    )
    write_json(OUTPUT / "candidate_review.json", review)
    print("Outcome-blind candidate review recorded; final models remain unchanged.")


if __name__ == "__main__":
    main()
