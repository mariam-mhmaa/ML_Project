"""Outcome-independent H2 source contract and deterministic feature formulas."""

from dataclasses import dataclass
import numpy as np
import pandas as pd

from src.preprocessing.shared import COUNT_MISSING_MARKERS, parse_child_counts


CORE_SOURCES = tuple("""
    LeadTime MarketSegment CustomerType StaysInWeekendNights StaysInWeekNights
    Adults Children Babies IsRepeatedGuest PreviousCancellations PreviousBookingsNotCanceled
    Meal ReservedRoomType RequiredCarParkingSpaces TotalOfSpecialRequests
""".split())
OPTIONAL_SOURCES = ("DistributionChannel", "ArrivalDateMonth", "Country")
COUNTS = frozenset(CORE_SOURCES) - {"MarketSegment", "CustomerType", "Meal", "ReservedRoomType"}
BLOCKED = frozenset("""
    IsCanceled ADR ReservationStatus ReservationStatusDate BookingChanges
    DepositType AssignedRoomType DaysInWaitingList Agent Company ArrivalDateYear
    ArrivalDateWeekNumber ArrivalDateDayOfMonth
""".split())
MONTHS = tuple("""
    January February March April May June July August September October November December
""".split())
GROUPS = ("booking", "stay", "guests", "history", "service")
PARTY = ("Adults", "Children", "Babies")
STAY = ("StaysInWeekendNights", "StaysInWeekNights")
HISTORY = ("PreviousCancellations", "PreviousBookingsNotCanceled")


@dataclass(frozen=True)
class Feature:
    group: str
    kind: str
    sources: tuple[str, ...]
    formula: str


FEATURES = {}


def _add(group, kind, names):
    for name in names.split():
        FEATURES[name] = Feature(group, kind, (name,), name)


_add("booking", "numeric", "LeadTime")
_add("booking", "nominal", "MarketSegment CustomerType DistributionChannel")
_add("stay", "numeric", "StaysInWeekendNights StaysInWeekNights")
_add("guests", "numeric", "Adults Children Babies")
_add("history", "numeric", "PreviousCancellations PreviousBookingsNotCanceled")
_add("history", "binary", "IsRepeatedGuest")
_add("service", "numeric", "RequiredCarParkingSpaces TotalOfSpecialRequests")
_add("service", "nominal", "Meal ReservedRoomType")
FEATURES.update({
    "ArrivalMonth": Feature("booking", "cyclical", ("ArrivalDateMonth",), "sin/cos(2*pi*(month-1)/12)"),
    "ArrivalDateMonth": Feature("booking", "nominal", ("ArrivalDateMonth",), "arrival calendar month"),
    "DomesticMarket": Feature("booking", "nominal", ("Country",), "Portugal / International / missing"),
    "TotalNights": Feature("stay", "numeric", STAY, "weekday nights + weekend nights"),
    "WeekendRatio": Feature("stay", "ratio", STAY, "weekend nights / total nights, zero if undefined"),
    "HasZeroNights": Feature("stay", "binary", STAY, "total nights == 0"),
    "TotalGuests": Feature("guests", "numeric", PARTY, "adults + imputed children + babies"),
    "HasChildren": Feature("guests", "binary", ("Children", "Babies"), "imputed children + babies > 0"),
    "ChildRatio": Feature("guests", "ratio", PARTY, "(imputed children + babies) / total guests, zero if undefined"),
    "TotalPreviousBookings": Feature("history", "numeric", HISTORY, "previous canceled + previous non-canceled"),
    "HistoricalCancellationRatio": Feature("history", "ratio", HISTORY, "previous canceled / prior total, zero if undefined"),
    "SmoothedHistoricalCancellationRatio": Feature("history", "ratio", HISTORY, "(previous canceled + 0.5) / (prior total + 1), zero if no history"),
    "HasRecordedHistory": Feature("history", "binary", HISTORY, "prior total > 0"),
    "HasParkingRequest": Feature("service", "binary", ("RequiredCarParkingSpaces",), "requested parking spaces > 0"),
})
CONFLICTS = (
    ("TotalNights", *STAY), ("WeekendRatio", *STAY),
    ("TotalGuests", *PARTY), ("HasChildren", "ChildRatio", "Children", "Babies"),
    ("ChildRatio", *PARTY), ("TotalPreviousBookings", *HISTORY, "HasRecordedHistory"),
    ("HistoricalCancellationRatio", *HISTORY, "SmoothedHistoricalCancellationRatio"),
    ("SmoothedHistoricalCancellationRatio", *HISTORY),
    ("HasParkingRequest", "RequiredCarParkingSpaces"),
    ("ArrivalMonth", "ArrivalDateMonth"), ("MarketSegment", "DistributionChannel"),
)


def validate_features(names, allow_overlap=False):
    """Reject unknown, blocked, repeated, and unintentionally overlapping features."""
    if not names or len(set(names)) != len(names):
        raise ValueError("Select unique features")
    unknown = set(names) - FEATURES.keys()
    if unknown:
        raise ValueError(f"Ineligible or unknown features: {sorted(unknown)}")
    if not allow_overlap:
        for name, *overlaps in CONFLICTS:
            if name in names and (overlap := set(overlaps).intersection(names)):
                raise ValueError(f"{name} overlaps {sorted(overlap)}; declare allow_overlap to compare deliberately")


def normalize_sources(frame, sources):
    """Normalize grouping keys and model inputs through the same static rules."""
    if frame.columns.has_duplicates or set(sources) - set(frame.columns):
        raise ValueError("Missing or duplicated H2 source columns")
    normalized = {}
    for name in sources:
        if name not in CORE_SOURCES and name not in OPTIONAL_SOURCES:
            raise ValueError(f"Ineligible source field {name}")
        text = frame[name].astype("string").str.strip()
        text = text.mask(text.str.upper().isin(COUNT_MISSING_MARKERS))
        if name == "Children":
            normalized[name] = parse_child_counts(text)
        elif name in COUNTS:
            numeric = pd.to_numeric(text, errors="coerce").to_numpy(dtype=float, na_value=np.nan)
            if not np.isfinite(numeric).all() or (numeric < 0).any() or (numeric % 1 != 0).any():
                raise ValueError(f"{name} must contain finite nonnegative integer counts")
            if name == "IsRepeatedGuest" and not np.isin(numeric, [0, 1]).all():
                raise ValueError("IsRepeatedGuest must be binary")
            normalized[name] = numeric
        elif name == "Country":
            normalized[name] = text.str.upper().replace({"TMP": "TLS", "CN": "CHN"})
        elif name == "ArrivalDateMonth":
            text = text.str.capitalize()
            if (text.notna() & ~text.isin(MONTHS)).any():
                raise ValueError("Invalid arrival month")
            normalized[name] = text
        else:
            normalized[name] = text
    return pd.DataFrame(normalized, index=frame.index)


def _ratio(numerator, denominator):
    return numerator.div(denominator.where(denominator.gt(0))).fillna(0)


def engineer(name, src):
    if name in src:
        return src[name]
    if name in {"TotalNights", "WeekendRatio", "HasZeroNights"}:
        total = src[STAY[0]] + src[STAY[1]]
        return {"TotalNights": lambda: total, "WeekendRatio": lambda: _ratio(src[STAY[0]], total),
                "HasZeroNights": lambda: total.eq(0).astype(float)}[name]()
    if name in {"TotalGuests", "ChildRatio", "HasChildren"}:
        children = src["Children"] + src["Babies"]
        if name == "HasChildren":
            return children.gt(0).astype(float)
        total = children + src["Adults"]
        return total if name == "TotalGuests" else _ratio(children, total)
    if name in {"TotalPreviousBookings", "HistoricalCancellationRatio",
                "SmoothedHistoricalCancellationRatio", "HasRecordedHistory"}:
        canceled, other = (src[column] for column in HISTORY)
        total = canceled + other
        if name == "SmoothedHistoricalCancellationRatio":
            return ((canceled + .5) / (total + 1)).where(total.gt(0), 0)
        return {"TotalPreviousBookings": lambda: total,
                "HistoricalCancellationRatio": lambda: _ratio(canceled, total),
                "HasRecordedHistory": lambda: total.gt(0).astype(float)}[name]()
    if name == "HasParkingRequest":
        return src["RequiredCarParkingSpaces"].gt(0).astype(float)
    if name == "DomesticMarket":
        country = src["Country"]
        return country.map(lambda value: "Portugal" if value == "PRT" else "International", na_action="ignore")
    if name == "ArrivalMonth":
        month = src["ArrivalDateMonth"].map({month: i for i, month in enumerate(MONTHS)})
        if month.isna().any():
            raise ValueError("Cyclical encoding requires a known arrival month")
        angle = month.to_numpy() * (2 * np.pi / 12)
        return np.column_stack((np.sin(angle), np.cos(angle)))
    raise ValueError(f"Unknown engineered feature {name}")
