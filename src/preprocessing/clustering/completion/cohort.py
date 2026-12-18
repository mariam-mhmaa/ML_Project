"""Eligibility and predictor projection for complete-cohort descriptive clustering."""

import pandas as pd

from src.preprocessing.clustering.feature_contract import PARTY, normalize_sources
from src.preprocessing.clustering.population import RAW, SOURCES, fingerprint


def eligible_guests(raw):
    party = normalize_sources(raw, PARTY)
    return party.fillna(0).sum(axis=1).gt(0)


def read_descriptive_bookings(root, expected_sha):
    """Read the raw H2 predictor projection in original order after configuration freeze."""
    source = root / RAW
    if fingerprint(source) != expected_sha:
        raise ValueError("The raw H2 snapshot differs from the approved source")
    raw = pd.read_csv(source, usecols=list(SOURCES), dtype=str, keep_default_na=False)
    raw.index = pd.Index([f"h2-{expected_sha[:16]}-{i:06d}" for i in range(1, len(raw) + 1)], name="booking_id")
    keep = eligible_guests(raw)
    excluded = pd.DataFrame({
        "booking_id": raw.index[~keep], "raw_record_number": (~keep.to_numpy()).nonzero()[0] + 1,
        "reason": "no_positive_recorded_guest_count",
    })
    return raw.loc[keep], excluded
