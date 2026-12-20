"""Describe cancellation AFTER fitting; outcome values never enter model selection."""
import pandas as pd
from scipy.stats import spearmanr

from src.clustering.common import read_json, write_csv, write_json
from src.clustering.completion import verify_freeze
from src.clustering.research.focused_investigation import OUTPUT
from src.preprocessing.clustering.population import ROOT, RAW, fingerprint


def main():
    decision = OUTPUT / "candidate_review.json"
    if not decision.exists():
        raise FileNotFoundError("Record the outcome-blind candidate review before loading cancellation labels.")
    frozen = verify_freeze()
    assert fingerprint(ROOT / RAW) == frozen["protected_sources"][RAW]
    assignments_path = ROOT / "outputs/clustering/completion/assignments.csv"
    assignments = pd.read_csv(assignments_path, usecols=["booking_id", "raw_record_number", "kmeans_optimized", "gmm_optimized"])
    source = pd.read_csv(ROOT / RAW, usecols=["IsCanceled", "TotalOfSpecialRequests"])
    source.index = pd.RangeIndex(1, len(source) + 1, name="raw_record_number")
    assert source.IsCanceled.isin([0, 1]).all()
    bookings = assignments.merge(source, left_on="raw_record_number", right_index=True, validate="one_to_one")
    assert len(bookings) == 79163 and bookings.booking_id.is_unique
    approved_names = read_json(ROOT / "src/clustering/configs/completion_names.json")
    overall = []
    for name, frame in [("Raw H2", source), ("Eligible segmentation cohort", bookings)]:
        overall.append(dict(population=name, bookings=len(frame), cancelled=int(frame.IsCanceled.sum()),
                            cancellation_rate=float(frame.IsCanceled.mean())))
    cluster_rows = []
    for model, algorithm in [("kmeans_optimized", "K-Means"), ("gmm_optimized", "GMM")]:
        for cluster, group in bookings.groupby(model, sort=True):
            cluster_rows.append(dict(algorithm=algorithm, cluster=int(cluster),
                name=approved_names[model][str(cluster)]["name"], bookings=len(group),
                cancelled=int(group.IsCanceled.sum()), cancellation_rate=float(group.IsCanceled.mean()),
                mean_special_requests=float(group.TotalOfSpecialRequests.mean()),
                cohort_cancellation_rate=float(bookings.IsCanceled.mean())))
    request_rows = []
    for count, group in bookings.groupby("TotalOfSpecialRequests", sort=True):
        request_rows.append(dict(special_requests=int(count), bookings=len(group), cancelled=int(group.IsCanceled.sum()),
            cancellation_rate=float(group.IsCanceled.mean()), booking_share=len(group)/len(bookings)))
    request_by_outcome = bookings.groupby("IsCanceled").TotalOfSpecialRequests.agg(["count", "mean", "median"]).reset_index()
    folder = OUTPUT / "post_fit_descriptions"
    write_csv(folder / "overall.csv", pd.DataFrame(overall))
    write_csv(folder / "cluster_cancellation.csv", pd.DataFrame(cluster_rows))
    write_csv(folder / "requests_cancellation.csv", pd.DataFrame(request_rows))
    write_csv(folder / "requests_by_outcome.csv", request_by_outcome)
    write_json(folder / "interpretation.json", dict(
        analysis="Post-fitting descriptive association in the recorded reservation snapshot",
        pearson_request_count_cancellation=float(bookings.TotalOfSpecialRequests.corr(bookings.IsCanceled)),
        spearman_request_count_cancellation=float(spearmanr(bookings.TotalOfSpecialRequests, bookings.IsCanceled).statistic),
        cancellation_used_for_fitting=False, cancellation_used_for_selection=False,
        approved_assignments_sha256=fingerprint(assignments_path),
        outcome_blind_candidate_review_sha256=fingerprint(decision),
        timing_caveat="Requests may be added after booking creation; cancellation can affect the opportunity to accumulate requests. No request timestamps or causal identification are available.",
        retention_rationale="Recorded service requirements are retained by agreement. BookingChanges explicitly counts lifecycle amendments; this distinction does not prove requests are timing-leakage-free.",
        inference="Observed association only. Cluster names and cancellation rates are not cancellation classifiers or evidence of a causal service effect."))
    print(pd.DataFrame(overall).to_string(index=False))
    print(pd.DataFrame(cluster_rows)[["algorithm", "name", "bookings", "cancellation_rate"]].to_string(index=False))
    print(pd.DataFrame(request_rows).to_string(index=False))


if __name__ == "__main__":
    main()
