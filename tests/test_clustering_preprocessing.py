"""Tests for the grouped population and fitted feature contract."""

import csv
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import joblib
import numpy as np
import pandas as pd

from src.preprocessing.clustering import population
from src.preprocessing.clustering.feature_contract import CORE_SOURCES, OPTIONAL_SOURCES
from src.preprocessing.clustering.population import Population, PopulationPolicy, build_population, grouping_ids, panel
from src.preprocessing.clustering.transformers import BookingPreprocessor


def bookings(rows=12):
    data = []
    for i in range(rows):
        row = dict.fromkeys(CORE_SOURCES, "0")
        row.update(LeadTime=str(i * 7), Adults="2", Children="1" if i % 3 else "0",
                   MarketSegment="Direct" if i < rows - 1 else "Aviation", CustomerType="Transient",
                   StaysInWeekNights=str(i % 4), StaysInWeekendNights=str(i % 2),
                   PreviousCancellations=str(i % 2), PreviousBookingsNotCanceled=str(i % 3),
                   IsRepeatedGuest=str(i % 2), Meal="BB ", ReservedRoomType="A",
                   TotalOfSpecialRequests=str(i % 4), RequiredCarParkingSpaces=str(i % 2),
                   DistributionChannel="Direct", ArrivalDateMonth="January" if i % 2 else "December",
                   Country="PRT", IsCanceled=str(i % 2), ADR=str(i * 10), ReservationStatus="Canceled")
        data.append(row)
    return pd.DataFrame(data, index=[f"b-{i}" for i in range(rows)])


def config(*features, **kwargs):
    return dict(features=[item if isinstance(item, dict) else {"name": item} for item in features], **kwargs)


class FeatureTests(unittest.TestCase):
    def test_engineering_and_zero_denominator_are_explicit(self):
        source = bookings(4)
        source.loc["b-0", ["Adults", "Children"]] = ["0", "0"]
        source.loc["b-2", "Children"] = ""
        prep = BookingPreprocessor(config("TotalNights", "WeekendRatio", "TotalGuests", "ChildRatio",
                                          "HasRecordedHistory", "HistoricalCancellationRatio", "HasParkingRequest"))
        data = prep.fit_transform(source)
        # Observed fitting child counts are 0, 1, 0. Missing child count becomes 0.
        np.testing.assert_allclose(data[0], [0, 0, 0, 0, 0, 0, 0])
        np.testing.assert_allclose(data[1], [2, .5, 3, 1/3, 1, .5, 1])
        self.assertEqual(data[2, 2], 2)
        self.assertEqual(prep.manifest()["children_median"], 0)

    def test_fit_parameters_are_unchanged_by_validation_observations(self):
        fitting = bookings().iloc[:8]
        first = bookings().iloc[8:].copy()
        second = first.copy()
        second.loc[:, "LeadTime"] = "9000"
        second.loc[:, "Children"] = "9"
        second.loc[:, "MarketSegment"] = "Other validation only"
        prep = BookingPreprocessor(config({"name": "LeadTime", "scaler": "standard"},
                                          "TotalGuests", "MarketSegment",
                                          pca={"n_components": 2})).fit(fitting)
        before = joblib.hash(prep)
        a = prep.transform(first)
        b = prep.transform(second)
        self.assertFalse(np.array_equal(a, b))
        self.assertEqual(joblib.hash(prep), before)
        self.assertNotIn("Other validation only", prep.fields_[2]["levels"])
        self.assertEqual(prep.child_imputer_.statistics_[0], 1)

    def test_missing_rare_unseen_and_normalized_distances(self):
        source = bookings()
        source.loc["b-0", "MarketSegment"] = None
        source.loc["b-1", "MarketSegment"] = "Groups"
        category = dict(name="MarketSegment", rare_threshold=.20, missing="indicator",
                        unseen="indicator", normalize_onehot=True, weight=.4)
        prep = BookingPreprocessor(config(category, group_weights={"booking": .5})).fit(source)
        separate = source.iloc[:3].copy()
        separate.loc["b-2", "MarketSegment"] = "New channel"
        data = prep.transform(separate)
        manifest = prep.manifest()
        self.assertEqual(len(manifest["output_columns"]), 4)
        self.assertEqual(prep.category_diagnostics(separate)["MarketSegment"]["unseen_rows"], 1)
        np.testing.assert_allclose(np.sum((data[0] - data[2]) ** 2), .2)
        self.assertIn("<Rare>", prep.fields_[0]["levels"])
        self.assertIn("MarketSegment=<Missing>", prep.get_feature_names_out())

    def test_invalid_sources_scalers_and_overlaps_fail_explicitly(self):
        source = bookings()
        for name in ["IsCanceled", "ADR", "ReservationStatus", "AssignedRoomType", "DaysInWaitingList"]:
            with self.subTest(name=name), self.assertRaisesRegex(ValueError, "Ineligible"):
                BookingPreprocessor(config(name)).fit(source)
        with self.assertRaisesRegex(ValueError, "overlaps"):
            BookingPreprocessor(config("TotalGuests", "Adults")).fit(source)
        with self.assertRaisesRegex(ValueError, "zero fitted IQR"):
            BookingPreprocessor(config({"name": "Adults", "scaler": "robust"})).fit(source)
        invalid = source.copy()
        invalid.loc["b-0", "Children"] = "bad"
        with self.assertRaises(ValueError):
            BookingPreprocessor(config("TotalGuests")).fit(invalid)
        invalid.loc["b-0", "LeadTime"] = "Inf"
        with self.assertRaises(ValueError):
            BookingPreprocessor(config("LeadTime")).fit(invalid)

    def test_bounded_scaling_cyclical_geometry_and_serialization(self):
        source = bookings()
        prep = BookingPreprocessor(config(
            {"name": "LeadTime", "scaler": "bounded", "upper_quantile": .8, "transform": "log1p"},
            "ArrivalMonth", "DomesticMarket", "DistributionChannel",
            drop_constants=True,
        )).fit(source)
        future = source.iloc[:2].copy()
        future.loc["b-0", "LeadTime"] = "10000"
        future.loc["b-1", "ArrivalDateMonth"] = "November"
        actual = prep.transform(future)
        self.assertEqual(actual[0, 0], 1)
        names = list(prep.get_feature_names_out())
        cycle = actual[:, [names.index("ArrivalMonth.sin"), names.index("ArrivalMonth.cos")]]
        np.testing.assert_allclose(np.linalg.norm(cycle[0] - cycle[1]), 2 * np.sin(np.pi / 12))
        self.assertTrue(any(not row["retained"] for row in prep.manifest()["encoded_columns"]))
        with TemporaryDirectory() as folder:
            target = Path(folder) / "prep.joblib"
            joblib.dump(prep, target)
            restored = joblib.load(target)
            np.testing.assert_allclose(restored.transform(future), actual)
            np.testing.assert_array_equal(restored.get_feature_names_out(), names)

    def test_experimental_scalers_and_history_configurations(self):
        source = bookings()
        prep = BookingPreprocessor(config({"name": "LeadTime", "scaler": "robust", "transform": "sqrt"},
                                          {"name": "TotalNights", "scaler": "minmax"},
                                          "SmoothedHistoricalCancellationRatio")).fit(source)
        output = prep.transform(source)
        self.assertTrue(np.isfinite(output).all())
        self.assertEqual(output[0, 2], 0)
        self.assertAlmostEqual(output[1, 2], .5)
        self.assertEqual(output[:, 1].max(), 1)

    def test_approved_reference_budgets_and_feature_manifest(self):
        current = json.loads((population.ROOT / "src/clustering/configs/feature_definitions.json").read_text(encoding="utf-8"))
        source = bookings()
        reference = BookingPreprocessor(current["reference"]).fit(source)
        output = reference.transform(source)
        by_group = {}
        for row in reference.output_manifest_:
            by_group.setdefault(row["group"], []).append(row["position"])
        for positions in by_group.values():
            delta = output[:, None, positions] - output[None, :, positions]
            self.assertLessEqual(float((delta ** 2).sum(axis=2).max()), .2 + 1e-12)
        self.assertTrue(all(row["sources"] for row in reference.output_manifest_))


def write_fixture(root):
    base = bookings(28).reset_index(drop=True)
    base.loc[1, list(CORE_SOURCES)] = base.loc[0, list(CORE_SOURCES)]
    base.loc[1, "IsCanceled"] = "1"
    base.loc[1, "LeadTime"] = "0.0"
    base.loc[3, "Country"] = "CN"
    base.loc[5, "Adults"] = "0"
    base.loc[5, "Children"] = "0"
    clean = base.drop(index=5).copy()
    clean.loc[3, "Country"] = "CHN"
    training = clean.iloc[:-4]
    files = {population.RAW: base, population.CLEAN: clean, population.TRAIN: training,
             population.EXCLUSIONS: pd.DataFrame({"raw_record_number": [6], "reason": ["zero_guests"]})}
    for key, frame in files.items():
        path = root / key
        path.parent.mkdir(parents=True, exist_ok=True)
        frame.to_csv(path, index=False, quoting=csv.QUOTE_MINIMAL)
    test = root / "data/preprocessed/test.csv"
    test.write_text("Protected supervised test data", encoding="utf-8")
    return test


class PopulationTests(unittest.TestCase):
    def test_group_and_partition_invariants_with_protected_inputs(self):
        with TemporaryDirectory() as folder:
            root = Path(folder)
            test = write_fixture(root)
            before = {path: population.fingerprint(path) for path in [test, *(root / key for key in population.INPUTS)]}
            real_read = pd.read_csv
            real_open = Path.open

            def forbid_test_csv(path, *args, **kwargs):
                self.assertNotEqual(Path(path), test)
                return real_read(path, *args, **kwargs)

            def forbid_test_open(path, *args, **kwargs):
                self.assertNotEqual(path, test)
                return real_open(path, *args, **kwargs)

            with patch.object(Path, "open", forbid_test_open), patch.object(pd, "read_csv", forbid_test_csv):
                first = build_population(root, root / "manifest")
                second = build_population(root, root / "replay")
                self.assertEqual(first.metadata["version"], second.metadata["version"])
                pd.testing.assert_frame_equal(first.membership, second.membership)
                self.assertEqual(first.membership.iloc[0].group_id, first.membership.iloc[1].group_id)
                self.assertEqual(first.membership.iloc[0].partition, first.membership.iloc[1].partition)
                self.assertFalse(first.membership.raw_record_number.eq(6).any())
                with self.assertRaisesRegex(ValueError, "only"):
                    first.load_development("test")
                with self.assertRaises(ValueError):
                    first.load_development("fit", first.ids("validation")[:1])
                ids, details = panel(first.ids("validation"), 2, 17)
                self.assertEqual(details, panel(first.ids("validation"), 2, 17)[1])
                self.assertEqual(list(first.load_development("validation", ids[::-1]).index), ids[::-1])
            for path, digest in before.items():
                self.assertEqual(population.fingerprint(path), digest)

    def test_alternative_eligibility_is_versioned_and_manifest_tampering_fails(self):
        with TemporaryDirectory() as folder:
            root = Path(folder)
            write_fixture(root)
            original = build_population(root, root / "generated")
            variant = build_population(root, root / "generated",
                                       PopulationPolicy(restore_raw_ids=(6,), exclude_zero_nights=True))
            self.assertNotEqual(original.metadata["version"], variant.metadata["version"])
            self.assertIn(6, variant.membership.raw_record_number.tolist())
            self.assertEqual(variant.membership.loc[variant.membership.raw_record_number.eq(6)].iloc[0].shared_train_record_number, 0)
            self.assertGreater(variant.metadata["exclusion_counts"]["zero_nights_policy"], 0)
            path = variant.path / "exclusions.csv"
            path.write_bytes(path.read_bytes() + b"1000,changed\n")
            with self.assertRaisesRegex(ValueError, "fingerprint"):
                Population.open(root, variant.path)

    def test_grouping_uses_no_outcomes_or_imputation(self):
        frame = bookings(3)
        frame.loc["b-1", list(CORE_SOURCES)] = frame.loc["b-0", list(CORE_SOURCES)]
        frame.loc["b-1", "Children"] = ""
        frame.loc["b-0", "Children"] = "NA"
        before = grouping_ids(frame)
        frame.loc[:, "ADR"] = "71"
        frame.loc[:, "IsCanceled"] = "63"
        self.assertEqual(grouping_ids(frame), before)
        self.assertEqual(before[0], before[1])
        frame.loc["b-1", "Children"] = "0"
        self.assertNotEqual(grouping_ids(frame)[1], before[1])


if __name__ == "__main__":
    unittest.main()
