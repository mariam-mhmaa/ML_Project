"""Check the TA input contract and real outputs when artifacts are present."""
from unittest import TestCase, skipUnless
from unittest.mock import patch
from pathlib import Path
from fastapi import HTTPException
from main import app, booking, load_models, predict, report, STORE

# --- Example reservation for testing ---
#We use one example reservation to test the same path as a manual booking
SAMPLE = dict(Arrival="2017-07-15", LeadTime="30", ArrivalDateWeekNumber="",
              StaysInWeekendNights="2", StaysInWeekNights="3", Adults="2",
              Children="0", Babies="0", Meal="BB", Country="PRT",
              MarketSegment="Online TA", DistributionChannel="TA/TO",
              IsRepeatedGuest="0", PreviousCancellations="0",
              PreviousBookingsNotCanceled="0", ReservedRoomType="A",
              Agent="", Company="", CustomerType="Transient",
              RequiredCarParkingSpaces="0", TotalOfSpecialRequests="1")


class HotelTests(TestCase):
    # --- Check both links to the clustering report ---
    def test_clustering_report_resolves_after_cleanup(self):
        response = report()
        self.assertEqual(Path(response.path).name, "report.md")
        self.assertTrue(Path(response.path).is_file())
        #We check both links still point to the clustering report after the cleanup
        report_paths = {route.path for route in app.routes if getattr(route, "endpoint", None) is report}
        self.assertEqual(report_paths, {"/docs/clustering/report.md", "/docs/clustering/completion_report.md"})

    # --- Check that one booking gives 23 model inputs ---
    def test_manual_booking(self):
        sample = booking(SAMPLE)
        #One reservation should give us one row with all 23 model inputs
        self.assertEqual(sample.shape, (1, 23))
        self.assertEqual(sample.iloc[0]["ArrivalDateMonth"], "July")
        self.assertEqual(sample.iloc[0]["ArrivalDateWeekNumber"], "28")
        self.assertEqual(sample.iloc[0]["Agent"], "NULL")
        self.assertEqual(booking(dict(SAMPLE, ArrivalDateWeekNumber="29")).iloc[0]["ArrivalDateWeekNumber"], "29")

    # --- Reject invalid bookings and target fields ---
    def test_reject_leakage_and_invalid_bookings(self):
        #We try invalid inputs including sending the answers ADR and IsCanceled with the form
        for changes in ({"ADR":"100"}, {"IsCanceled":"1"}, {"ReservationStatus":"Canceled"},
                        {"Adults":"0"}, {"Children":"-1"}, {"Arrival":"2017-02-29"},
                        {"ArrivalDateWeekNumber":"54"}, {"LeadTime":"0.1"},
                        {"StaysInWeekNights":"0", "StaysInWeekendNights":"0"}):
            with self.subTest(changes=changes), self.assertRaises(ValueError):
                booking(dict(SAMPLE, **changes))

    # --- Check what happens when models are missing ---
    def test_missing_artifacts(self):
        #We temporarily empty the model list to check the message for missing models
        with patch.object(app.state, "models", {}, create=True), self.assertRaises(HTTPException) as err:
            predict(SAMPLE)
        self.assertEqual(err.exception.status_code, 503)

    # --- Compare the app's answers with both saved models ---
    @skipUnless(all((STORE / (name+".joblib")).exists() for name in ("regression","classification")),
                "Run prepare_gui.py to include fitted model checks")
    def test_predictions_match_both_saved_pipelines(self):
        models = load_models()
        with patch.object(app.state, "models", models, create=True):
            for values in (SAMPLE, dict(SAMPLE, LeadTime="3", Children="", Agent="999999", Country="EGY")):
                #We compare what the app returns with what the saved models predict for the same booking
                actual = predict(values)
                frame = booking(values)
                self.assertEqual(actual["adr"], round(float(models["regression"].predict(frame)[0]), 2))
                self.assertEqual(actual["canceled"], bool(models["classification"].predict(frame)[0]))
                self.assertAlmostEqual(actual["probability"], models["classification"].predict_proba(frame)[0, 1])
