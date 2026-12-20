"""Exercise the integrated evidence routes without fitting or new dependencies."""
import asyncio
import csv
from html.parser import HTMLParser
import json
from pathlib import Path
import unittest
from unittest.mock import patch
from urllib.parse import unquote, urljoin

import numpy as np
import pandas as pd

from main import app
from gui.clustering_evidence import evidence_data, explorer_data, ROOT, SUPPLEMENT
from src.clustering.completion import load_descriptive_model, verify_freeze


async def request(path):
    """Call the real ASGI router; no optional HTTP client dependency is needed."""
    messages = []
    async def receive():
        return {"type": "http.request", "body": b"", "more_body": False}
    async def send(message):
        messages.append(message)
    scope = dict(type="http", asgi={"version": "3.0", "spec_version": "2.4"},
                 http_version="1.1", method="GET", scheme="http", path=unquote(path),
                 raw_path=path.encode(), query_string=b"", root_path="",
                 headers=[(b"host", b"127.0.0.1")], client=("127.0.0.1", 1), server=("127.0.0.1", 8382))
    await app(scope, receive, send)
    status = next(message["status"] for message in messages if message["type"] == "http.response.start")
    body = b"".join(message.get("body", b"") for message in messages if message["type"] == "http.response.body")
    return status, body


class Links(HTMLParser):
    def __init__(self):
        super().__init__()
        self.links = []
    def handle_starttag(self, tag, attrs):
        attributes = dict(attrs)
        if tag == "a" and attributes.get("href"):
            self.links.append(attributes["href"])


class ClusteringGUIIntegrationTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.data = evidence_data()

    def test_final_decision_matches_frozen_models_features_and_weights(self):
        frozen = verify_freeze()
        for algorithm in ["kmeans", "gmm"]:
            actual = self.data["approved"][algorithm]
            self.assertEqual(actual["id"], frozen["selection"]["optimized"][algorithm])
            self.assertEqual(actual["parameters"], frozen["models"][algorithm + "_optimized"]["parameters"])
        km, gmm = self.data["approved"]["kmeans"], self.data["approved"]["gmm"]
        self.assertEqual(km["parameters"]["n_init"], 10)
        self.assertEqual(km["k"], 4)
        features = km["preprocessing"]["features"]
        self.assertEqual(len(features), 5)
        self.assertEqual({row["name"]: row["weight"] for row in features if "weight" in row},
                         {"TotalOfSpecialRequests": .65, "WeekendRatio": .65})
        self.assertEqual(len(gmm["preprocessing"]["features"]), 2)
        self.assertEqual(gmm["parameters"]["covariance_type"], "diag")
        self.assertEqual(gmm["parameters"]["reg_covar"], .005)
        self.assertEqual(self.data["population"], {"fit_rows": 44329, "validation_rows": 9499, "silhouette_panel_rows": 3000})

    def test_api_serves_recorded_control_metrics_without_recomputation(self):
        status, body = asyncio.run(request("/api/clustering/evidence"))
        self.assertEqual(status, 200)
        data = json.loads(body)
        self.assertEqual(len(data["trials"]), 77)
        with (SUPPLEMENT / "controlled_comparison.csv").open(encoding="utf-8", newline="") as source:
            self.assertEqual(data["controls"], list(csv.DictReader(source)))
        indexed = {row["id"]: row for row in data["trials"]}
        for row in data["controls"]:
            metrics = indexed[row["id"]]["metrics"][row["space"]]
            for metric in ["silhouette", "davies_bouldin", "calinski_harabasz"]:
                self.assertAlmostEqual(float(row[metric]), metrics[metric], places=6)

    def test_weight_and_post_fitting_tables_are_complete(self):
        self.assertEqual(len(self.data["weights"]), 5)
        self.assertEqual({(row["request"], row["weekend"]) for row in self.data["weights"]},
                         {(.65, .65), (.5, .65), (1, .65), (.65, .5), (.65, 1)})
        cancellation = self.data["cancellations"]
        self.assertEqual(len(cancellation["clusters"]), 6)
        self.assertEqual(len(cancellation["requests"]), 6)
        self.assertEqual(sum(int(row["bookings"]) for row in cancellation["requests"]), 79163)
        self.assertEqual(sum(int(row["cancelled"]) for row in cancellation["requests"]), 33079)

    def test_saved_clustering_inference_matches_the_recorded_example(self):
        example = json.loads((SUPPLEMENT / "inference_example.json").read_text(encoding="utf-8"))
        booking = pd.DataFrame([example["input"]])
        with patch("src.clustering.common.fit_model", side_effect=AssertionError("Inference must not fit")):
            for algorithm in ["kmeans", "gmm"]:
                pipeline = load_descriptive_model(algorithm)
                expected = example["models"][algorithm]
                self.assertEqual(int(pipeline.predict(booking)[0]), expected["cluster"])
                np.testing.assert_allclose(pipeline.named_steps["preprocess"].transform(booking)[0],
                                           expected["transformed"], atol=1e-12, rtol=0)
                if algorithm == "gmm":
                    np.testing.assert_allclose(pipeline.predict_proba(booking)[0], expected["responsibilities"], atol=1e-12, rtol=0)

    def test_all_original_and_supplementary_clustering_graphs_are_served(self):
        paths = [row["path"] for rows in self.data["figures"].values() for row in rows]
        paths.extend(row["svg"] for row in self.data["figures"]["Supplementary investigation"])
        paths.extend("/outputs/clustering/completion/figures/" + path.name for path in (ROOT / "outputs/clustering/completion/figures").glob("*.png"))
        paths.extend("/hierarchy/" + path.name for path in (ROOT / "gui/hierarchy").glob("*.png"))
        self.assertEqual(len(paths), 64)
        for path in paths:
            with self.subTest(path=path):
                status, body = asyncio.run(request(path))
                self.assertEqual(status, 200)
                expected = ROOT / (path.lstrip("/") if path.startswith(("/outputs/", "/docs/")) else "gui/" + path.lstrip("/"))
                self.assertEqual(body, expected.read_bytes())

    def test_supplementary_dashboard_links_resolve_in_the_application(self):
        status, body = asyncio.run(request("/outputs/clustering/final_investigation/index.html"))
        self.assertEqual(status, 200)
        parser = Links()
        parser.feed(body.decode("utf-8"))
        for href in parser.links:
            if href.startswith(("#", "http", "mailto:")):
                continue
            path = urljoin("/outputs/clustering/final_investigation/index.html", href)
            with self.subTest(path=path):
                self.assertEqual(asyncio.run(request(path))[0], 200)

    def test_main_gui_focuses_final_models_and_preserves_separate_dashboards(self):
        html = (SUPPLEMENT / "index.html").read_text(encoding="utf-8")
        self.assertIn("Final configurations retained", html)
        self.assertIn("Historical outcome-blind reasoning", html)
        self.assertNotIn("Pending decisions:", html)
        self.assertIn("data.finalDecision.gmm", html)
        source = (ROOT / "gui/clustering-explorer.js").read_text(encoding="utf-8")
        navigation = (ROOT / "gui/results.js").read_text(encoding="utf-8")
        index = (ROOT / "gui/index.html").read_text(encoding="utf-8")
        self.assertIn("not independent test results", source)
        self.assertIn("Cancellation rates are descriptive outcomes and were not used to fit or select the clustering models.", source)
        self.assertIn("tabs(['Comparison','K-Means & GMM','Hierarchical']", navigation)
        self.assertNotIn("Supplementary evidence", navigation)
        self.assertNotIn("open-clustering-evidence", navigation)
        self.assertNotIn("completion/index.html", navigation)
        self.assertNotIn("final_investigation/index.html", source + navigation)
        self.assertIn('src="clustering-explorer.js"', index)
        self.assertNotIn('src="clustering-evidence.js"', index)

    def test_final_explorer_full_cohort_numbers_match_approved_references(self):
        status, body = asyncio.run(request("/api/clustering/explorer"))
        self.assertEqual(status, 200)
        data = json.loads(body)
        self.assertEqual(data["bookings"], 79163)
        self.assertEqual(data["silhouette_panel_rows"], 3000)
        expected = {
            "kmeans": [(20211, 25.53, 84, 3, 1.91, 1.35, 23.82),
                       (9362, 11.83, 73, 3, 3.22, .97, 36.97),
                       (14543, 18.37, 5, 1, 1.54, .48, 18.50),
                       (35047, 44.27, 120, 3, 1.80, .00, 63.10)],
            "gmm": [(60402, 76.30, 109, 3, 2.00, .52, 48.97),
                    (18761, 23.70, 6, 2, 1.79, .62, 18.66)],
        }
        for algorithm, rows in expected.items():
            model = data["models"][algorithm]
            self.assertEqual(model["cluster_count"], len(rows))
            self.assertEqual(model["input_count"], 5 if algorithm == "kmeans" else 2)
            self.assertEqual(round(model["silhouette"], 3), .209 if algorithm == "kmeans" else .283)
            for cluster, reference in zip(model["clusters"], rows):
                actual = (cluster["bookings"], round(100 * cluster["share"], 2), cluster["median_lead_time"],
                          cluster["median_nights"], round(cluster["mean_guests"], 2),
                          round(cluster["mean_requests"], 2), round(100 * cluster["cancellation_rate"], 2))
                self.assertEqual(actual, reference)
            self.assertAlmostEqual(sum(row["share"] for row in model["clusters"]), 1)
            self.assertEqual(sum(row["bookings"] for row in model["clusters"]), data["bookings"])
        # Preserve the recorded name and report its wording difference separately.
        self.assertEqual(data["models"]["gmm"]["clusters"][0]["name"], "Advance arrivals")

    def test_final_explorer_uses_recorded_unrounded_profiles_and_full_cohort_scores(self):
        data = explorer_data()
        recorded = json.loads((ROOT / "outputs/clustering/completion/results.json").read_text())
        for algorithm, model in data["models"].items():
            key = algorithm + "_optimized"
            self.assertEqual(model["silhouette"], recorded[key]["metrics"]["behaviour_reference"]["silhouette"])
            with (ROOT / "outputs/clustering/completion/models" / key / "profiles.csv").open(encoding="utf-8") as source:
                profiles = {(int(row["cluster"]), row["field"], row["statistic"]): float(row["value"])
                            for row in csv.DictReader(source) if row["assignment"] == "hard"}
            for cluster in model["clusters"]:
                self.assertEqual(cluster["mean_guests"], profiles[(cluster["cluster"], "TotalGuestsObserved", "mean")])
                self.assertEqual(cluster["median_lead_time"], profiles[(cluster["cluster"], "LeadTime", "median")])

    def test_final_explorer_configuration_is_compact_and_matches_retained_settings(self):
        data = explorer_data()
        km, gmm = data["models"]["kmeans"], data["models"]["gmm"]
        self.assertEqual(dict((r["name"], r["value"]) for r in km["parameters"]), {
            "Number of clusters": 4, "Initialization": "K-Means++", "Number of initializations": 10,
            "Algorithm": "Lloyd", "Maximum iterations": 300, "Tolerance": .0001, "Random seed": 42})
        self.assertEqual(dict((r["name"], r["value"]) for r in gmm["parameters"]), {
            "Number of components": 2, "Covariance type": "Diagonal", "Regularization": .005,
            "Number of initializations": 3, "Initialization method": "K-Means", "Maximum iterations": 200,
            "Tolerance": .001, "Random seed": 42})
        self.assertEqual([r["weight"] for r in km["features"]], [1, 1, 1, .65, .65])
        self.assertTrue(all(r["transformation"] == "Log(1 + value), standardized" for r in gmm["features"]))
        serialized = json.dumps(data)
        for internal in ["kmeans-compact", "gmm-timing", "sha256", "manifest", "outputs/", "trial_roles"]:
            self.assertNotIn(internal, serialized)

    def test_evidence_routes_do_not_expose_models_splits_or_unpublished_exports(self):
        for path in ["/data/raw/H2.csv", "/data/preprocessed/test.csv", "/artifacts/clustering/completion/gmm_optimized.joblib",
                     "/outputs/clustering/final_investigation/../../../../.git/config",
                     "/outputs/clustering/robustness_review/temporal_membership.csv",
                     "/docs/clustering/member5_figures/../Member_4_Report.docx"]:
            with self.subTest(path=path):
                self.assertEqual(asyncio.run(request(path))[0], 404)


if __name__ == "__main__":
    unittest.main()
