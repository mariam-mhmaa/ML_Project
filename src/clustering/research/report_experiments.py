"""Supplement the report with equal estimator-fitting budgets on fixed validation rows."""

from time import perf_counter
import warnings

import numpy as np
import pandas as pd
from scipy.cluster.hierarchy import cut_tree, linkage
from threadpoolctl import threadpool_limits

from src.clustering.common import (
    Comparison, fit_model, open_population, read_json, scores, write_csv, write_json,
)
from src.clustering.completion import FREEZE, verify_freeze
from src.clustering.evaluation import cluster_sizes
from src.clustering.member5_compare import extend
from src.preprocessing.clustering.population import ROOT, digest_json, fingerprint
from src.preprocessing.clustering.transformers import BookingPreprocessor


OUTPUT = ROOT / "outputs/clustering/report"


def run():
    frozen = verify_freeze()
    protocol = frozen["development_protocol"]
    population = open_population()
    fitting = population.load_development("fit")
    validation = population.load_development("validation")
    sample = fitting.sample(n=5000, random_state=42)
    assert not sample.index.intersection(validation.index).size
    references = {name: BookingPreprocessor(spec).fit(fitting) for name, spec in protocol["references"].items()}
    comparison = Comparison(validation, references, "reused_validation")
    published_panels = read_json(ROOT / "outputs/clustering/member5/panels.json")
    assert comparison.panel_metadata == published_panels["validation"]
    rows, assignments = [], pd.DataFrame(index=validation.index)
    for algorithm, representation in (("kmeans", "compact"), ("gmm", "timing"), ("hierarchical", "compact")):
        tick = perf_counter()
        prep = BookingPreprocessor(protocol["representations"][representation]).fit(fitting)
        X, Y = prep.transform(sample), prep.transform(validation)
        preparation_seconds = perf_counter() - tick
        if algorithm == "hierarchical":
            tick = perf_counter()
            with warnings.catch_warnings(record=True) as caught:
                tree = linkage(X, method="average", metric="euclidean")
            elapsed = perf_counter() - tick
            labels = cut_tree(tree, n_clusters=[2]).ravel()
            tick = perf_counter()
            predicted = extend(Y, X, labels, "euclidean")
            inference = perf_counter() - tick
            captured = [str(item.message) for item in caught]
            parameters = dict(linkage="average", metric="euclidean", clusters=2)
            configuration = "compact average euclidean 2"
        else:
            config = frozen["models"][f"{algorithm}_optimized"]
            model, elapsed, captured = fit_model(config, X)
            tick = perf_counter()
            predicted = model.predict(Y)
            inference = perf_counter() - tick
            parameters = config["parameters"]
            configuration = config["id"]
        label = pd.Series(predicted, index=validation.index)
        assignments[algorithm] = label
        metrics = comparison.evaluate(label)
        metrics["native"] = scores(Y, label, label.index, ("reused_validation", representation), comparison.panel)
        sizes = cluster_sizes(label)
        for space, values in metrics.items():
            rows.append(dict(algorithm=algorithm, configuration=configuration, fitting_rows=len(sample),
                             preprocessing_fit_rows=len(fitting), validation_rows=len(validation),
                             scoring_space=space, fit_seconds=elapsed, inference_seconds=inference,
                             preparation_seconds=preparation_seconds, clusters=len(sizes),
                             min_share=min(item["share"] for item in sizes), **values))
        if algorithm == "hierarchical":
            expected = pd.read_csv(ROOT / "outputs/clustering/member5/optimized_reused_validation.csv", index_col=0)
            np.testing.assert_array_equal(label, expected.loc[label.index, "cluster"])
        write_json(OUTPUT / "supplement" / f"{algorithm}.json", {
            "configuration": configuration, "parameters": parameters, "warnings": captured,
            "sizes": sizes, "metrics": metrics,
        })
        print(f"{algorithm}: fit={elapsed:.4f}s, validation={metrics['behaviour_reference']}", flush=True)
    write_csv(OUTPUT / "sample_budget.csv", pd.DataFrame(rows))
    write_csv(OUTPUT / "supplement/validation_assignments.csv", assignments.rename_axis("booking_id"), index=True)
    write_json(OUTPUT / "sample_budget_protocol.json", {
        "question": "How do the fixed selected pipelines perform with the same estimator-fitting sample budget?",
        "freeze_sha256": fingerprint(FREEZE), "sample_rows": len(sample), "sample_seed": 42,
        "sample_booking_ids": sample.index.tolist(), "sample_ordered_ids_sha256": digest_json(sample.index.tolist()),
        "validation_rows": len(validation), "validation_panel": comparison.panel_metadata,
        "preprocessing_fit_rows": len(fitting), "native_threads": 1,
        "source_sha256": fingerprint(ROOT / "src/clustering/research/report_experiments.py"),
        "fixed_main_configurations": True, "hierarchical_validation_assignments_reproduced": True,
        "interpretation": "Shared estimator-fitting budget. Features, cluster counts and prediction rules retain their selected settings.",
    })
    verify_freeze()


if __name__ == "__main__":
    with threadpool_limits(limits=1):
        run()
