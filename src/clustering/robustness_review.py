"""Retrospective validation of fixed clustering configurations, isolated from selection.

Use only the original fit/validation union, leave the historical clustering test
and supervised test populations outside this experiment, and never save models.
"""
from copy import deepcopy
from pathlib import Path
import json

import numpy as np
import pandas as pd
from sklearn.metrics import adjusted_rand_score, silhouette_samples
from threadpoolctl import threadpool_limits

from src.clustering.common import (
    Comparison, cluster_alignment, fit_model, open_population, read_json,
    scores, write_csv, write_json,
)
from src.clustering.completion import verify_freeze
from src.clustering.evaluation import cluster_sizes
from src.preprocessing.clustering.population import ROOT, digest_json, fingerprint
from src.preprocessing.clustering.transformers import BookingPreprocessor


OUTPUT = ROOT / "outputs/clustering/robustness_review"
METRICS, OVERLAPS, STABILITY, PROFILES = [], [], [], []
SEEDS = (17, 73)


def collisions(X, Y, ids):
    columns = [f"x{i}" for i in range(X.shape[1])]
    train = pd.DataFrame(X, columns=columns).drop_duplicates()
    other = pd.DataFrame(Y, columns=columns)
    other["position"] = np.arange(len(other))
    matches = other.merge(train, on=columns, how="inner").position.to_numpy()
    mask = np.zeros(len(Y), dtype=bool)
    mask[matches] = True
    return pd.Series(mask, index=ids)


def profile(scope, key, raw, labels):
    numeric = raw[["LeadTime", "StaysInWeekendNights", "StaysInWeekNights", "Adults", "Children", "Babies", "TotalOfSpecialRequests"]].apply(pd.to_numeric)
    numeric["TotalNights"] = numeric.StaysInWeekendNights + numeric.StaysInWeekNights
    numeric["TotalGuestsObserved"] = numeric.Adults + numeric.Children + numeric.Babies
    for cluster in sorted(labels.unique()):
        group = numeric.loc[labels.eq(cluster)]
        item = dict(scope=scope, model=key, cluster=int(cluster), rows=len(group), share=len(group) / len(raw))
        for name in ["LeadTime", "TotalNights", "TotalGuestsObserved", "TotalOfSpecialRequests"]:
            item[name + "_mean"] = float(group[name].mean())
            item[name + "_median"] = float(group[name].median())
        PROFILES.append(item)


def assess(scope, train, valid, configs, protocol, membership, repeat_seeds=True):
    assert not train.index.intersection(valid.index).size
    refs = {name: BookingPreprocessor(spec).fit(train) for name, spec in protocol["references"].items()}
    comparison = Comparison(valid, refs, scope)
    outputs = pd.DataFrame(index=valid.index)
    fitted_groups = set(membership.loc[train.index, "group_id"])
    overlap_groups = int(membership.loc[valid.index, "group_id"].isin(fitted_groups).sum())
    write_json(OUTPUT / scope / "partition.json", {
        "fit_rows": len(train), "evaluation_rows": len(valid),
        "fit_ordered_ids_sha256": digest_json(train.index.tolist()),
        "evaluation_ordered_ids_sha256": digest_json(valid.index.tolist()),
        "evaluation_rows_with_original_group_in_fit": overlap_groups,
        "panel": comparison.panel_metadata,
    })
    prepared = {}
    for key, config in configs.items():
        name = config["representation"]
        if name not in prepared:
            prep = BookingPreprocessor(protocol["representations"][name]).fit(train)
            prepared[name] = (prep, prep.transform(train), prep.transform(valid))
            write_json(OUTPUT / scope / f"{name}_preprocessing.json", prep.manifest())
        prep, X, Y = prepared[name]
        model, seconds, warnings = fit_model(config, X)
        labels = pd.Series(model.predict(Y), index=valid.index)
        fit_labels = pd.Series(model.predict(X), index=train.index)
        outputs[key] = labels
        mask = collisions(X, Y, valid.index)
        sizes = cluster_sizes(labels)
        quality = comparison.evaluate(labels)
        quality["native"] = scores(Y, labels, valid.index, (scope, name), comparison.panel)
        converged = bool(model.converged_) if hasattr(model, "converged_") else model.n_iter_ < config["parameters"]["max_iter"]
        for space, values in quality.items():
            METRICS.append(dict(scope=scope, model=key, configuration=config["id"], fit_rows=len(train),
                evaluation_rows=len(valid), space=space, fit_seconds=seconds, clusters=len(sizes),
                min_share=min(x["share"] for x in sizes), seen_rows=int(mask.sum()),
                seen_share=float(mask.mean()), converged=converged, warnings=" | ".join(warnings), **values))
        profile(scope, key, valid, labels)
        if key.endswith("optimized"):
            for space in comparison.matrices:
                # Conditional means retain distances to the SAME complete panel,
                # rather than defining different clustering tasks for each subset.
                values = silhouette_samples(comparison.distances[space].to_numpy(), labels.loc[comparison.panel], metric="precomputed")
                panel_seen = mask.loc[comparison.panel].to_numpy()
                for seen in (True, False):
                    selected = panel_seen == seen
                    OVERLAPS.append(dict(scope=scope, model=key, space=space, pattern="seen" if seen else "unseen",
                        rows=int((mask == seen).sum()), panel_rows=int(selected.sum()),
                        mean_panel_silhouette=float(values[selected].mean()) if selected.any() else None,
                        negative_panel_share=float((values[selected] < 0).mean()) if selected.any() else None))
            fitted_shares = fit_labels.value_counts(normalize=True)
            evaluated_shares = labels.value_counts(normalize=True)
            tv = float((fitted_shares.subtract(evaluated_shares, fill_value=0)).abs().sum() / 2)
            diagnostic = dict(configuration=config["id"], parameters=config["parameters"],
                convergence=converged, warnings=warnings, fit_validation_share_total_variation=tv,
                original_group_overlap_rows=overlap_groups, encoded_overlap_rows=int(mask.sum()), sizes=sizes)
            if hasattr(model, "predict_proba"):
                probability = model.predict_proba(Y)
                diagnostic.update(mean_max_probability=float(probability.max(axis=1).mean()),
                    uncertain_share=float((probability.max(axis=1) < .8).mean()),
                    mean_validation_log_density=float(model.score(Y)))
            if repeat_seeds:
                for seed in SEEDS:
                    altered = deepcopy(config)
                    altered["parameters"]["random_state"] = seed
                    other, _, other_warnings = fit_model(altered, X)
                    predicted = pd.Series(other.predict(Y), index=valid.index)
                    matched = cluster_alignment(labels, predicted)
                    STABILITY.append(dict(scope=scope, model=key, seed=seed,
                        ari=float(adjusted_rand_score(labels, predicted)),
                        weakest_jaccard=min(x["jaccard"] for x in matched), warnings=" | ".join(other_warnings)))
            write_json(OUTPUT / scope / f"{key}_diagnostics.json", diagnostic)
        print(f"{scope} {key}: behaviour SS={quality['behaviour_reference']['silhouette']:.4f}, "
              f"mixed SS={quality['mixed_reference']['silhouette']:.4f}, seen={mask.mean():.1%}", flush=True)
    write_csv(OUTPUT / scope / "assignments.csv", outputs.rename_axis("booking_id"), index=True)


def run():
    if (OUTPUT / "protocol.json").exists():
        raise FileExistsError("Review evidence already exists; preserve it rather than overwrite it.")
    frozen = verify_freeze()
    protected = set(frozen["protected_sources"]) | set(frozen["files"])
    protected |= {str(p.relative_to(ROOT)).replace("\\", "/") for p in (ROOT / "outputs/clustering/completion").rglob("*") if p.is_file()}
    protected |= {str(p.relative_to(ROOT)).replace("\\", "/") for p in (ROOT / "artifacts/clustering/completion").rglob("*") if p.is_file()}
    before = {name: fingerprint(ROOT / name) for name in sorted(protected)}
    population = open_population()
    fitting = population.load_development("fit")
    validation = population.load_development("validation")
    pool = pd.concat([fitting, validation])
    membership = population.membership.set_index("booking_id")
    assert len(pool) == 53828 and pool.index.is_unique
    assert set(membership.loc[pool.index, "partition"]) == {"fit", "validation"}
    # Calendar fields define evaluation membership only, never estimator inputs.
    dates = pd.read_csv(ROOT / "data/raw/H2.csv", usecols=["ArrivalDateYear", "ArrivalDateMonth", "ArrivalDateDayOfMonth"])
    parsed = pd.to_datetime(dates.ArrivalDateYear.astype(str) + "-" + dates.ArrivalDateMonth.str.strip() + "-" + dates.ArrivalDateDayOfMonth.astype(str), format="%Y-%B-%d", errors="raise")
    arrival = pd.Series(parsed.iloc[membership.loc[pool.index, "raw_record_number"].to_numpy() - 1].to_numpy(), index=pool.index)
    specs = frozen["development_protocol"]
    configs = frozen["models"]
    historical = read_json(ROOT / "outputs/clustering/review_benchmark/freeze.json")
    old_scores = pd.read_csv(ROOT / "outputs/clustering/review_benchmark/comparison.csv")
    audit = dict(earlier_models=historical["selection"]["optimized"], current_models=frozen["selection"]["optimized"],
        historical_test_rows=json.loads(old_scores.loc[old_scores.partition.eq("test")].to_json(orient="records")),
        current_model_test_rows_in_archive=int(old_scores.configuration.isin(frozen["selection"]["optimized"].values()).sum()),
        interpretation="Archived held-out scores belong to earlier configurations. No fresh untouched test claim is made.")
    write_json(OUTPUT / "historical_test_audit.json", audit)
    cutoffs = []
    # Both fixed fractions and seeds are specified before inspecting any scores.
    sorted_dates = arrival.sort_values()
    for fraction in (.70, .80):
        cutoff = sorted_dates.iloc[int(len(sorted_dates) * fraction)]
        earlier, later = pool.loc[arrival.lt(cutoff)], pool.loc[arrival.ge(cutoff)]
        later_groups = set(membership.loc[later.index, "group_id"])
        purged = earlier.loc[~membership.loc[earlier.index, "group_id"].isin(later_groups)]
        assert arrival.loc[earlier.index].max() < arrival.loc[later.index].min()
        assert not set(membership.loc[purged.index, "group_id"]) & later_groups
        cutoffs.append(dict(target_fit_fraction=fraction, cutoff=cutoff.strftime("%Y-%m-%d"),
            earlier_rows=len(earlier), later_rows=len(later), purged_fit_rows=len(purged), removed_rows=len(earlier)-len(purged),
            later_original_fit_rows=int(membership.loc[later.index, "partition"].eq("fit").sum()),
            later_original_validation_rows=int(membership.loc[later.index, "partition"].eq("validation").sum())))
    write_json(OUTPUT / "protocol.json", dict(
        study="retrospective-fixed-model-robustness", selection_frozen=True, model_updates=False,
        pool_rows=len(pool), pool="Original fit + validation only; historical clustering test and supervised test excluded",
        time_basis="Scheduled arrival date; not an observed booking-creation timestamp. Source predictors may reflect amendments.",
        not_untouched_test=True, cutoffs=cutoffs, seeds=[42, *SEEDS], threads=2,
        shared_references="Relearned from each earlier fitting population only; common across all four pipelines within each scope",
        overlap_score="Conditional mean of per-row Silhouette on the same complete 3,000-booking panel",
        configurations={key:{k:row[k] for k in ["id", "algorithm", "representation", "k", "parameters"]} for key,row in configs.items()},
        source_sha256=fingerprint(Path(__file__)), protected_before=before,
    ))
    assess("original_reused_validation", fitting, validation,
           {k:v for k,v in configs.items() if k.endswith("optimized")}, specs, membership, repeat_seeds=False)
    for item in cutoffs:
        cutoff = pd.Timestamp(item["cutoff"])
        earlier, later = pool.loc[arrival.lt(cutoff)], pool.loc[arrival.ge(cutoff)]
        groups = set(membership.loc[later.index, "group_id"])
        purged = earlier.loc[~membership.loc[earlier.index, "group_id"].isin(groups)]
        tag = str(round(item["target_fit_fraction"] * 100))
        assess(f"temporal_{tag}", earlier, later, configs, specs, membership)
        assess(f"temporal_{tag}_group_purged", purged, later, configs, specs, membership)
        write_csv(OUTPUT / f"temporal_{tag}_dates.csv", pd.DataFrame({"booking_id":pool.index,"arrival_date":arrival.values,
            "role":np.where(arrival.ge(cutoff), "evaluation", np.where(pool.index.isin(purged.index), "fit_retained", "fit_purged"))}))
    after = {name:fingerprint(ROOT / name) for name in before}
    assert before == after, "A protected input or primary output changed"
    verify_freeze()
    write_csv(OUTPUT / "metrics.csv", pd.DataFrame(METRICS))
    write_csv(OUTPUT / "pattern_overlap.csv", pd.DataFrame(OVERLAPS))
    write_csv(OUTPUT / "seed_stability.csv", pd.DataFrame(STABILITY))
    write_csv(OUTPUT / "profiles.csv", pd.DataFrame(PROFILES))
    write_json(OUTPUT / "verification.json", dict(protected_files_verified=len(before), protected_bytes_unchanged=True,
        isolated_output=str(OUTPUT.relative_to(ROOT)), fitted_models_saved=False, models_tuned=False,
        historical_test_rows_fitted_or_scored=False, supervised_test_rows_fitted_or_scored=False,
        supervised_test_csv_parsed=False,
        raw_calendar_metadata_read_for_all_rows=True,
        calendar_metadata_note="Only calendar fields are read from raw H2; experiment dates are then aligned to development IDs. Test bookings never enter fitting, scoring or cutoff selection.",
        metric_rows=len(METRICS), stability_rows=len(STABILITY), source_sha256=fingerprint(Path(__file__))))
    print("Completed robustness checks; all protected bytes unchanged.", flush=True)


if __name__ == "__main__":
    with threadpool_limits(limits=2):
        run()
