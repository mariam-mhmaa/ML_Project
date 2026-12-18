"""Feature ablations used to reproduce the archived and current comparisons."""

from copy import deepcopy

from src.preprocessing.clustering.feature_contract import FEATURES


def no_history_reference(primary):
    config = deepcopy(primary)
    config["name"] = "four_groups_no_history_v1"
    config["features"] = [item for item in config["features"] if FEATURES[item["name"]].group != "history"]
    config["group_weights"] = {group: .25 for group in primary["group_weights"] if group != "history"}
    return config


def variants(baseline):
    history = ("IsRepeatedGuest", "TotalPreviousBookings", "HistoricalCancellationRatio")
    stay = ("TotalNights", "WeekendRatio")
    guest = ("TotalGuests", "HasChildren")

    def substitute(remove=(), add=(), **config_options):
        config = deepcopy(baseline)
        config["features"] = [spec for spec in config["features"] if spec["name"] not in remove]
        config["features"].extend({"name": item} if isinstance(item, str) else item for item in add)
        return dict(config, **config_options)

    def numeric(name, scaler="standard", transform="identity", **options):
        return dict(name=name, scaler=scaler, transform=transform, **options)

    configs = {
        "mixed": deepcopy(baseline),
        "history_counts": substitute(history, [numeric(field, transform="log1p") for field in
                                              ("PreviousCancellations", "PreviousBookingsNotCanceled")]),
        "history_repeat": substitute(history, ["IsRepeatedGuest"]),
        "history_flag": substitute(history, ["HasRecordedHistory"]),
        "history_none": substitute(history),
        "history_quarter": substitute(group_weights={"history": .25}),
        "history_bounded": substitute(["TotalPreviousBookings"], [
            numeric("TotalPreviousBookings", "bounded", "log1p", upper_quantile=.99)]),
        "parking_count": substitute(["HasParkingRequest"], ["RequiredCarParkingSpaces"]),
        "parking_none": substitute(["HasParkingRequest"]),
        "parking_quarter": substitute(["HasParkingRequest"], [{"name": "HasParkingRequest", "weight": .25}]),
        "channel_instead": substitute(["MarketSegment"], ["DistributionChannel"]),
        "customer_none": substitute(["CustomerType"]),
        "market_none": substitute(["MarketSegment"]),
        "stay_counts": substitute(stay, [numeric(field, transform="log1p") for field in
                                        ("StaysInWeekNights", "StaysInWeekendNights")]),
        "guest_counts": substitute(guest, ["Adults", "Children", "Babies"]),
        "guest_ratio": substitute(["HasChildren"], ["ChildRatio"]),
        "guest_total": substitute(["HasChildren"]),
        "lead_minmax": substitute(["LeadTime"], [numeric("LeadTime", "minmax", "log1p")]),
        "lead_robust": substitute(["LeadTime"], [numeric("LeadTime", "robust", "log1p")]),
        "lead_raw": substitute(["LeadTime"], [numeric("LeadTime")]),
    }
    for name, spec in configs.items():
        if name != "mixed":
            spec["name"] = name
    return configs
