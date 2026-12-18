"""Compact behavioural representations and fixed, distinct comparison geometries."""

from copy import deepcopy


def numeric(name, transform="identity", scaler="standard", **options):
    return dict(name=name, transform=transform, scaler=scaler, **options)


def nominal(name, weight):
    return dict(name=name, normalize_onehot=True, rare_threshold=.01, weight=weight,
                missing="indicator", unseen="rare")


def completion_features(benchmark):
    lead = numeric("LeadTime", "log1p")
    stay = numeric("TotalNights", "log1p")
    party = numeric("TotalGuests")
    requests = numeric("TotalOfSpecialRequests", "sqrt", weight=.65)
    weekend = numeric("WeekendRatio", scaler="none", weight=.65)
    party_flag = dict(name="HasChildren", weight=.30)
    booking = [lead, stay, party, requests, weekend]
    result = dict(deepcopy(benchmark))
    result.update({
        "behaviour": dict(name="behaviour", features=booking + [party_flag]),
        "compact": dict(name="compact", features=booking),
        "compact_mixed": dict(name="compact_mixed", features=booking + [party_flag, nominal("MarketSegment", .5)]),
        "bounded_numeric": dict(name="bounded_numeric", features=[
            numeric("LeadTime", "log1p", "bounded", upper_quantile=.995),
            numeric("TotalNights", "log1p", "bounded", upper_quantile=.995),
            numeric("TotalGuests", scaler="bounded", upper_quantile=.995, weight=.50),
            numeric("TotalOfSpecialRequests", "sqrt", "bounded", upper_quantile=.995, weight=.65),
            dict(weekend, weight=.25), dict(party_flag, weight=.12)]),
        "timing": dict(name="timing", features=[lead, stay]),
        "timing_party": dict(name="timing_party", features=[lead, stay, party]),
        "timing_requests": dict(name="timing_requests", features=[lead, stay, requests]),
        "timing_linear": dict(name="timing_linear", features=[numeric("LeadTime", "sqrt"), numeric("TotalNights", "sqrt")]),
    })
    for n in (3, 5):
        result[f"pca{n}"] = dict(deepcopy(benchmark["history_none"]), name=f"pca{n}",
                                 pca={"n_components": n}, drop_constants=True)
    return result


def completion_references():
    continuous = [numeric("LeadTime", "log1p", "bounded", weight=.25),
                  numeric("TotalNights", "log1p", "bounded", weight=.20),
                  dict(name="WeekendRatio", weight=.10),
                  numeric("TotalGuests", scaler="bounded", weight=.15),
                  numeric("TotalOfSpecialRequests", scaler="bounded", weight=.15),
                  dict(name="HasChildren", weight=.10), dict(name="HasParkingRequest", weight=.05)]
    mixed = [dict(spec, weight=.75 * spec["weight"]) for spec in continuous]
    mixed += [nominal("MarketSegment", .10), nominal("CustomerType", .065),
              nominal("ReservedRoomType", .055), nominal("Meal", .03)]
    return {"behaviour_reference": dict(name="behaviour_reference", features=continuous),
            "mixed_reference": dict(name="mixed_reference", features=mixed)}
