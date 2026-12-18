"""Development-only checks for representation effects and apparent cluster structure."""

import argparse

import numpy as np
import pandas as pd
from scipy.stats.contingency import association
from threadpoolctl import threadpool_limits

from src.clustering.evaluation import cluster_sizes, distance_contributions
from src.clustering.final_study import OUTPUT, THREADS, Comparison, Development, fit_model, write_csv, write_json
from src.clustering.profiles import booking_profiles
from src.preprocessing.clustering.feature_contract import CORE_SOURCES, normalize_sources
from src.preprocessing.clustering.transformers import BookingPreprocessor


BLOCKS = (
    ("LeadTime",), ("MarketSegment", "DistributionChannel", "CustomerType"),
    ("StaysInWeekendNights", "StaysInWeekNights"), ("Adults", "Children", "Babies"),
    ("IsRepeatedGuest", "PreviousCancellations", "PreviousBookingsNotCanceled"),
    ("Meal",), ("ReservedRoomType",), ("RequiredCarParkingSpaces",), ("TotalOfSpecialRequests",),
    ("ArrivalDateMonth",), ("Country",),
)


def shuffle_blocks(data, seed):
    if {column for block in BLOCKS for column in block} != set(data.columns):
        raise ValueError("The permutation control must account for every eligible source")
    rng = np.random.default_rng(seed)
    result = data.copy()
    for block in BLOCKS:
        columns = list(block)
        result[columns] = data[columns].iloc[rng.permutation(len(data))].to_numpy()
    return result


def diagnose(ids):
    study = Development()
    options = {r["id"]: r for r in study.records() if r["status"] == "completed"}
    normal = normalize_sources(study.fit, (*CORE_SOURCES, "DistributionChannel"))
    normal["TotalNights"] = normal.StaysInWeekNights + normal.StaysInWeekendNights
    normal["TotalGuestsObserved"] = normal[["Adults", "Children", "Babies"]].sum(axis=1, min_count=3)
    numeric = normal.select_dtypes("number")
    stats = numeric.describe(percentiles=[.5, .9, .95, .99]).T
    stats["missing"] = numeric.isna().sum()
    stats["zero_share"] = numeric.eq(0).mean()
    stats["skew"] = numeric.skew()
    stats["log1p_skew"] = np.log1p(numeric).skew()
    write_csv(OUTPUT / "diagnostics/fit_numeric.csv", stats.rename_axis("field"), index=True)
    write_csv(OUTPUT / "diagnostics/fit_spearman.csv", numeric.corr(method="spearman"), index=True)
    write_csv(OUTPUT / "diagnostics/fit_distributions.csv", normal[["LeadTime", "TotalNights", "TotalGuestsObserved",
                                                                  "TotalOfSpecialRequests"]])
    categorical = pd.concat({name: normal[name].value_counts(dropna=False) for name in
                             ("MarketSegment", "DistributionChannel", "CustomerType", "Meal", "ReservedRoomType")})
    write_csv(OUTPUT / "diagnostics/fit_categories.csv", categorical.rename("rows").rename_axis(["field", "level"])
              .reset_index().assign(share=lambda rows: rows["rows"] / len(normal)))
    geometry = {}
    for name, prep in study.references.items():
        matrix = pd.DataFrame(study.comparison.matrices[name].to_numpy(), columns=prep.get_feature_names_out())
        geometry[name] = distance_contributions(matrix, prep.output_manifest_)
    for name in ("mixed", "history_none", "bounded"):
        prep, _, Y, _ = study.prepared(name)
        geometry[f"native_{name}"] = distance_contributions(pd.DataFrame(Y, columns=prep.get_feature_names_out()),
                                                          prep.output_manifest_)
    write_json(OUTPUT / "diagnostics/geometry.json", {"study_key": study.key, "spaces": geometry,
                                                     "market_channel_cramers_v": float(association(pd.crosstab(
                                                         normal.MarketSegment, normal.DistributionChannel).to_numpy()))})
    final = []
    for seed in (47, 79, 109):
        fit = shuffle_blocks(study.fit, seed)
        validation = shuffle_blocks(study.validation, seed + 1000)
        comparison = Comparison(validation, study.references, "permuted_validation")
        for identifier in ids:
            config = options[identifier]
            prep = BookingPreprocessor(study.native[config["representation"]]).fit(fit)
            model, elapsed, captured = fit_model(config, prep.transform(fit))
            labels = pd.Series(model.predict(prep.transform(validation)), index=validation.index)
            metrics = comparison.evaluate(labels)
            final.append({"id": identifier, "seed": seed, "fit_seconds": elapsed, "warnings": captured,
                          "smallest_share": min(row["share"] for row in cluster_sizes(labels)),
                          **{f"{space}_{metric}": value for space, values in metrics.items() for metric, value in values.items()}})
    write_csv(OUTPUT / "diagnostics/permutation.csv", pd.DataFrame(final))
    for identifier in ids:
        config = options[identifier]
        _, X, Y, _ = study.prepared(config["representation"])
        model, _, _ = fit_model(config, X)
        labels = pd.Series(model.predict(Y), index=study.validation.index)
        write_csv(OUTPUT / "diagnostics" / f"{identifier}-profiles.csv", booking_profiles(study.validation, labels))


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("ids", nargs="+")
    args = parser.parse_args(argv)
    with threadpool_limits(limits=THREADS):
        diagnose(args.ids)


if __name__ == "__main__":
    main()
