"""Versioned clustering populations based on the existing, protected split boundary."""

from collections import Counter
from dataclasses import asdict, dataclass
from hashlib import sha256
from pathlib import Path
import csv
import json
import math
import os
import tempfile

import numpy as np
import pandas as pd

from src.preprocessing.clustering.feature_contract import CORE_SOURCES, OPTIONAL_SOURCES, normalize_sources


ROOT = Path(__file__).resolve().parents[3]
RAW = "data/raw/H2.csv"
CLEAN = "data/preprocessed/H2_preprocessed.csv"
TRAIN = "data/preprocessed/train.csv"
EXCLUSIONS = "outputs/data_quality/preprocessing_exclusions.csv"
INPUTS = (RAW, CLEAN, TRAIN, EXCLUSIONS)
PARTITIONS = ("fit", "validation", "test")
SOURCES = CORE_SOURCES + OPTIONAL_SOURCES
MANIFEST_SCHEMA = 1


def fingerprint(path):
    with Path(path).open("rb") as stream:
        return sha256_file(stream)


def sha256_file(stream):
    digest = sha256()
    for chunk in iter(lambda: stream.read(1 << 20), b""):
        digest.update(chunk)
    return digest.hexdigest()


def digest_json(value):
    return sha256(json.dumps(value, separators=(",", ":"), sort_keys=True, allow_nan=False).encode()).hexdigest()


def _rows(path):
    with path.open(encoding="utf-8-sig", newline="") as stream:
        reader = csv.reader(stream)
        header, rows = tuple(next(reader)), list(map(tuple, reader))
        if reader.line_num != len(rows) + 1:
            raise ValueError("Source CSV must have one physical line per record")
    if len(set(header)) != len(header) or any(len(row) != len(header) for row in rows):
        raise ValueError(f"Invalid source shape: {path.name}")
    return header, rows


@dataclass(frozen=True)
class PopulationPolicy:
    seed: int = 42
    fractions: tuple = (.70, .15, .15)
    exclude_zero_nights: bool = False
    restore_raw_ids: tuple = ()
    exclude_raw_ids: tuple = ()

    def __post_init__(self):
        if (len(self.fractions) != 3 or any(f <= 0 for f in self.fractions)
                or not math.isclose(sum(self.fractions), 1)):
            raise ValueError("Provide three positive fractions summing to 1")
        for ids in (self.restore_raw_ids, self.exclude_raw_ids):
            if len(set(ids)) != len(ids) or any(type(i) is not int or i <= 0 for i in ids):
                raise ValueError("Policy IDs must be unique positive raw record numbers")
        if set(self.restore_raw_ids) & set(self.exclude_raw_ids):
            raise ValueError("A booking cannot be both restored and excluded")


def grouping_ids(frame):
    canonical = normalize_sources(frame, CORE_SOURCES).astype(object)
    canonical = canonical.where(canonical.notna(), None)
    return [digest_json(row) for row in canonical.itertuples(index=False, name=None)]


def partition_groups(groups, seed, fractions):
    """Shuffle group order and draw by remaining row capacity.

    Allocating large groups to the largest partition first would systematically
    change duplicate multiplicities across the evaluation populations.
    """
    counts = Counter(groups)
    if len(counts) < len(PARTITIONS):
        raise ValueError("At least three independent input groups are required")
    rng = np.random.default_rng(seed)
    # Stable input ordering controls the random tie-break across platforms and CSV order.
    order = rng.permutation(sorted(counts)).tolist()
    targets = np.asarray(fractions) * len(groups)
    realized = np.zeros(len(PARTITIONS), dtype=int)
    assignments = {}
    for index, group in enumerate(order):
        empty = np.flatnonzero(realized == 0)
        remaining = targets - realized
        if len(order) - index == len(empty):
            part = empty[np.argmax(remaining[empty])]
        else:
            feasible = np.flatnonzero(remaining >= counts[group])
            if len(feasible):
                cumulative = np.cumsum(remaining[feasible])
                draw = rng.random() * cumulative[-1]
                part = feasible[np.searchsorted(cumulative, draw, side="right")]
            else:
                part = np.argmax(remaining)
        assignments[group] = PARTITIONS[part]
        realized[part] += counts[group]
    return [assignments[group] for group in groups]


def _lineage(root):
    raw_header, raw = _rows(root / RAW)
    clean_header, clean = _rows(root / CLEAN)
    train_header, train = _rows(root / TRAIN)
    ledger = pd.read_csv(root / EXCLUSIONS, usecols=["raw_record_number", "reason"])
    keyed_reasons = ledger.set_index("raw_record_number")["reason"]
    if not keyed_reasons.index.is_unique or keyed_reasons.isna().any():
        raise ValueError("Shared exclusion ledger is missing reasons or repeats raw record numbers")
    reasons = keyed_reasons.to_dict()
    if not (raw_header == clean_header == train_header):
        raise ValueError("Shared source schemas differ")
    if set(reasons) - set(range(1, len(raw) + 1)):
        raise ValueError("Shared exclusion ledger has invalid raw record numbers")
    country = raw_header.index("Country")
    clean_ids = []
    for record, row in enumerate(raw, 1):
        if record in reasons:
            continue
        normalized = {"TMP": "TLS", "CN": "CHN"}.get(row[country].strip())
        if normalized is not None:
            row = row[:country] + (normalized,) + row[country + 1:]
        if len(clean_ids) >= len(clean) or row != clean[len(clean_ids)]:
            raise ValueError(f"Raw-to-clean lineage mismatch at raw record {record}")
        clean_ids.append(record)
    if len(clean_ids) != len(clean):
        raise ValueError("Shared cleaned membership differs from the exclusion ledger")
    # Complete rows are opaque identity keys for this inherited join only. Grouping
    # below uses eligible inputs exclusively. No supervised test CSV is opened.
    train_counts, clean_counts = Counter(train), Counter(clean)
    if any(clean_counts[row] != count for row, count in train_counts.items()):
        raise ValueError("Ambiguous train membership within identical clean records")
    matches = [(raw_id, row) for raw_id, row in zip(clean_ids, clean, strict=True) if row in train_counts]
    if [row for _, row in matches] != train:
        raise ValueError("Shared train is not an order-preserving clean subsequence")
    return raw_header, raw, matches, reasons


def _write_json(path, value):
    """Publish a complete JSON file only once."""
    with path.open("x", encoding="utf-8") as stream:
        json.dump(value, stream, indent=2, ensure_ascii=False, allow_nan=False)
        stream.write("\n")


def build_population(root, parent, policy=PopulationPolicy()):
    root, parent = Path(root), Path(parent)
    fingerprints = {name: fingerprint(root / name) for name in INPUTS}
    header, raw, inherited, reasons = _lineage(root)
    if set(policy.restore_raw_ids) - reasons.keys():
        raise ValueError("Only rows in the historical exclusion ledger can be restored")
    if set(policy.exclude_raw_ids) - {rid for rid, _ in inherited}:
        raise ValueError("Only inherited shared-training rows can be explicitly excluded")
    source_positions = [header.index(name) for name in SOURCES]
    rows = [(rid, number, row) for number, (rid, row) in enumerate(inherited, 1)]
    rows.extend((rid, 0, raw[rid - 1]) for rid in sorted(policy.restore_raw_ids))
    features = pd.DataFrame([[row[i] for i in source_positions] for _, _, row in rows], columns=SOURCES)
    exclusions = {rid: reason for rid, reason in reasons.items() if rid not in policy.restore_raw_ids}
    exclude_ids = set(policy.exclude_raw_ids)
    eligible = []
    for (rid, _, _), (weekend, weekday) in zip(rows, features[["StaysInWeekendNights", "StaysInWeekNights"]].itertuples(index=False, name=None), strict=True):
        reason = ("explicit_policy_exclusion" if rid in exclude_ids else
                  "zero_nights_policy" if policy.exclude_zero_nights and float(weekend) + float(weekday) == 0 else "")
        eligible.append(not reason)
        if reason:
            exclusions[rid] = reason
    eligible_rows = [row for row, keep in zip(rows, eligible, strict=True) if keep]
    groups = grouping_ids(features.loc[eligible])
    partitions = partition_groups(groups, policy.seed, policy.fractions)
    raw_hash = fingerprints[RAW]
    membership = pd.DataFrame({
        "booking_id": [f"h2-{raw_hash[:16]}-{rid:06d}" for rid, _, _ in eligible_rows],
        "raw_record_number": [rid for rid, _, _ in eligible_rows],
        "shared_train_record_number": [number for _, number, _ in eligible_rows],
        "group_id": groups,
        "partition": partitions,
        "eligibility": ["inherited_shared_train" if number else "restored_historical_exclusion" for _, number, _ in eligible_rows],
    })
    excluded = pd.DataFrame(sorted(exclusions.items()), columns=["raw_record_number", "reason"])
    version_payload = {"schema": MANIFEST_SCHEMA, "sources": fingerprints, "policy": asdict(policy),
                       "grouping_features": list(CORE_SOURCES), "partition_algorithm": "randomized_capacity_v2"}
    version = "h2-" + digest_json(version_payload)[:16]
    parent.mkdir(parents=True, exist_ok=True)
    dest = parent / version
    validate_membership(membership, raw_hash)
    if dest.exists():
        existing = Population.open(root, dest)
        pd.testing.assert_frame_equal(existing.membership, membership)
        return existing
    with tempfile.TemporaryDirectory(dir=parent, prefix=".population-") as stage_dir:
        stage = Path(stage_dir) / version
        stage.mkdir()
        membership.to_csv(stage / "membership.csv.gz", index=False, lineterminator="\n",
                          compression={"method": "gzip", "compresslevel": 6, "mtime": 0})
        excluded.to_csv(stage / "exclusions.csv", index=False, lineterminator="\n")
        by_partition = membership.groupby("partition").agg(rows=("booking_id", "size"), groups=("group_id", "nunique"))
        metadata = {
            **version_payload, "version": version, "raw_rows": len(raw), "inherited_train_rows": len(inherited),
            "partition_counts": by_partition.to_dict(orient="index"),
            "exclusion_counts": excluded["reason"].value_counts().to_dict(),
            "membership_sha256": fingerprint(stage / "membership.csv.gz"),
            "exclusions_sha256": fingerprint(stage / "exclusions.csv"),
        }
        _write_json(stage / "manifest.json", metadata)
        os.rename(stage, dest)
    return Population.open(root, dest)


def validate_membership(membership, raw_hash):
    required = {"booking_id", "raw_record_number", "shared_train_record_number", "group_id", "partition", "eligibility"}
    if set(membership.columns) != required or set(membership["partition"]) != set(PARTITIONS):
        raise ValueError("Invalid membership schema or empty partition")
    if membership.isna().any().any() or membership["raw_record_number"].duplicated().any():
        raise ValueError("Invalid or duplicate raw row IDs")
    if (membership["raw_record_number"] <= 0).any() or (membership["shared_train_record_number"] < 0).any():
        raise ValueError("Row numbers must be positive, with 0 used only for restored rows")
    if not membership["group_id"].str.fullmatch(r"[0-9a-f]{64}").all():
        raise ValueError("Invalid group digest")
    if membership.groupby("group_id")["partition"].nunique().gt(1).any():
        raise ValueError("Identical eligibility inputs cross partitions")
    expected = membership["raw_record_number"].map(lambda rid: f"h2-{raw_hash[:16]}-{rid:06d}")
    if not membership["booking_id"].eq(expected).all():
        raise ValueError("Booking ID conflicts with raw provenance")
    inherited = membership["shared_train_record_number"].gt(0)
    if (membership.loc[inherited, "shared_train_record_number"].duplicated().any()
            or not membership["eligibility"].eq(np.where(inherited, "inherited_shared_train", "restored_historical_exclusion")).all()):
        raise ValueError("Invalid shared training lineage")


def panel(ids, size, seed):
    """Return a deterministic uniform panel in parent order with an ordered ID hash."""
    ids = list(ids)
    if len(ids) < 1 or len(set(ids)) != len(ids) or size < 1:
        raise ValueError("Panel requires unique IDs and a positive size")
    count = min(size, len(ids))
    positions = np.sort(np.random.default_rng(seed).choice(len(ids), size=count, replace=False))
    chosen = [ids[i] for i in positions]
    return chosen, {"method": "uniform_without_replacement", "seed": seed, "requested": size,
                    "rows": count, "parent_rows": len(ids), "parent_ordered_ids_sha256": digest_json(ids),
                    "ordered_ids_sha256": digest_json(chosen)}


@dataclass
class Population:
    root: Path
    path: Path
    metadata: dict
    membership: pd.DataFrame

    @classmethod
    def open(cls, root, path):
        root, path = Path(root), Path(path)
        data = json.loads((path / "manifest.json").read_text(encoding="utf-8"))
        payload = {key: data[key] for key in ("schema", "sources", "policy", "grouping_features", "partition_algorithm")}
        if (data["schema"] != MANIFEST_SCHEMA or data["version"] != "h2-" + digest_json(payload)[:16]
                or tuple(data["grouping_features"]) != CORE_SOURCES or set(data["sources"]) != set(INPUTS)):
            raise ValueError("Unsupported or invalid population manifest")
        for relative, expected in data["sources"].items():
            if fingerprint(root / relative) != expected:
                raise ValueError(f"Population source fingerprint changed: {relative}")
        for filename, key in (("membership.csv.gz", "membership_sha256"), ("exclusions.csv", "exclusions_sha256")):
            if fingerprint(path / filename) != data[key]:
                raise ValueError(f"Manifest data fingerprint changed: {filename}")
        membership = pd.read_csv(path / "membership.csv.gz")
        validate_membership(membership, data["sources"][RAW])
        actual = membership.groupby("partition").agg(rows=("booking_id", "size"), groups=("group_id", "nunique"))
        if data["partition_counts"] != actual.to_dict(orient="index"):
            raise ValueError("Partition totals disagree with manifest")
        return cls(root, path, data, membership)

    def ids(self, partition):
        if partition not in ("fit", "validation"):
            raise ValueError("Development access permits fitting and validation only")
        return self.membership.loc[self.membership["partition"].eq(partition), "booking_id"].tolist()

    def load_development(self, partition, ids=None):
        allowed = self.ids(partition)
        ids = list(allowed if ids is None else ids)
        if not ids or len(set(ids)) != len(ids) or set(ids) - set(allowed):
            raise ValueError("Requested booking IDs are outside the declared development partition")
        return self._load_rows(ids)

    def _load_rows(self, ids):
        chosen = self.membership.set_index("booking_id").loc[ids]
        inherited = chosen["shared_train_record_number"].gt(0)

        def select(filename, records):
            if records.empty:
                return pd.DataFrame(columns=list(SOURCES), index=records.index)
            keys = set(records)
            frame = pd.read_csv(self.root / filename, dtype=str, keep_default_na=False,
                                usecols=list(SOURCES), skiprows=lambda line: line != 0 and line not in keys)
            if fingerprint(self.root / filename) != self.metadata["sources"][filename]:
                raise ValueError(f"Population source changed during partition access: {filename}")
            if len(frame) != len(keys):
                raise ValueError("Manifest records could not be read")
            frame.index = records.sort_values().index
            return frame

        rows = select(TRAIN, chosen.loc[inherited, "shared_train_record_number"])
        if not inherited.all():
            restored = select(RAW, chosen.loc[~inherited, "raw_record_number"])
            rows = pd.concat([rows, restored])
        return rows.loc[ids]
