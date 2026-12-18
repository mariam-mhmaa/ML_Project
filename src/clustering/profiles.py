"""Original-unit hard and responsibility-weighted booking profiles."""

import numpy as np
import pandas as pd

from src.clustering.evaluation import cluster_sizes, validate_probabilities
from src.preprocessing.clustering.feature_contract import CORE_SOURCES, OPTIONAL_SOURCES, normalize_sources


QUANTILES = ((.10, "p10"), (.5, "median"), (.90, "p90"))
CATEGORICAL = {"MarketSegment", "CustomerType", "Meal", "ReservedRoomType", "ArrivalDateMonth", "Country",
               "DistributionChannel"}
MISSING_LEVEL = "<Missing>"


def _profile_frame(frame):
    columns = (*CORE_SOURCES, *(name for name in OPTIONAL_SOURCES if name in frame))
    src = normalize_sources(frame, columns)
    src["TotalNights"] = src["StaysInWeekNights"] + src["StaysInWeekendNights"]
    src["TotalGuestsObserved"] = src[["Adults", "Children", "Babies"]].sum(axis=1, min_count=3)
    src["TotalPreviousBookings"] = src["PreviousCancellations"] + src["PreviousBookingsNotCanceled"]
    src["HasRecordedHistory"] = src["TotalPreviousBookings"].gt(0).astype(float)
    src["HasParkingRequest"] = src["RequiredCarParkingSpaces"].gt(0).astype(float)
    child_flag = src["Children"].gt(0) | src["Babies"].gt(0)
    src["HasChildrenObserved"] = child_flag.astype(float).mask(src["Children"].isna() & ~child_flag)
    return src


def _summaries(data, weights):
    total = float(weights.sum())
    if total <= 0:
        return
    binary = {"IsRepeatedGuest", "HasRecordedHistory", "HasParkingRequest", "HasChildrenObserved"}
    for name, column in data.items():
        if name in CATEGORICAL:
            levels = column.fillna(MISSING_LEVEL)
            shares = pd.Series(np.asarray(weights), index=levels).groupby(level=0).sum() / total
            for value, share in shares.items():
                yield name, "category_share", str(value), float(share)
            continue
        valid = column.notna().to_numpy() & (weights > 0)
        yield name, "missing_share", "", float(weights[column.isna()].sum() / total)
        if not valid.any():
            continue
        values, w = column.to_numpy(dtype=float)[valid], weights[valid]
        if name in binary:
            yield name, "positive_share", "", float(np.average(values, weights=w))
        else:
            yield name, "mean", "", float(np.average(values, weights=w))
            order = np.argsort(values, kind="stable")
            cdf = np.cumsum(w[order]) / w.sum()
            for target, label in QUANTILES:
                yield name, label, "", float(values[order[np.searchsorted(cdf, target)]])


def booking_profiles(raw, labels, probabilities=None):
    if not raw.index.equals(labels.index):
        raise ValueError("Original bookings and labels must have identical ordered IDs")
    shares = cluster_sizes(labels)
    src = _profile_frame(raw)
    overall = {(field, stat, value): number for field, stat, value, number in _summaries(src, np.ones(len(src)))}
    distributions = []
    for row in shares:
        label = row["cluster"]
        distributions.append(("hard", label, labels.eq(label).to_numpy(dtype=float)))
    if probabilities is not None:
        validate_probabilities(probabilities, labels)
        distributions.extend(("responsibility", int(label), column.to_numpy()) for label, column in probabilities.items())
    result = []
    for kind, label, weights in distributions:
        for field, stat, value, number in _summaries(src, weights):
            base = overall.get((field, stat, value), 0.0)
            result.append({"assignment": kind, "cluster": label, "effective_bookings": float(weights.sum()),
                           "share_of_bookings": float(weights.mean()), "field": field, "statistic": stat,
                           "category": value, "value": number, "overall_value": base, "difference": number - base,
                           "lift": number / base if base > 0 and stat in {"category_share", "positive_share"} else None})
    return pd.DataFrame(result)


def distinctive_characteristics(profiles, per_cluster=5, minimum_support=3):
    candidates = profiles.loc[profiles["statistic"].isin(["category_share", "positive_share"])].copy()
    candidates = candidates.loc[candidates["effective_bookings"] * candidates["value"] >= minimum_support]
    candidates["absolute_share_difference"] = candidates["difference"].abs()
    return (candidates.sort_values(["absolute_share_difference", "field", "category"], ascending=[False, True, True])
            .groupby(["assignment", "cluster"], sort=False).head(per_cluster))
