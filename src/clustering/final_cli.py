"""Inspect saved H2 results, assign bookings, or compare hierarchical validation labels."""

import argparse
import json
from pathlib import Path

import joblib
import pandas as pd
from threadpoolctl import threadpool_limits

from src.clustering.evaluation import cluster_sizes
from src.clustering.final_evaluation import FREEZE, SUMMARY, read_json
from src.clustering.final_restore import load_verified_reproduction
from src.clustering.final_study import OUTPUT, THREADS, Comparison, open_population
from src.preprocessing.clustering.population import ROOT, digest_json, fingerprint


def load_verified(frozen, name):
    path = ROOT / name
    if not path.exists():
        return load_verified_reproduction(name)
    if fingerprint(path) != frozen["files"][name]:
        raise ValueError(f"Saved artifact differs from the frozen version: {name}")
    return joblib.load(path)


def load_model(algorithm, role="optimized"):
    """Return the fitted sklearn pipeline and its documented source schema."""
    frozen = read_json(FREEZE)
    model = frozen["models"][f"{algorithm}_{role}"]
    return load_verified(frozen, model["artifact"]), model


def assign(pipeline, bookings):
    labels = pipeline.predict(bookings)
    results = pd.DataFrame({"cluster": labels}, index=bookings.index)
    if hasattr(pipeline, "predict_proba"):
        probabilities = pd.DataFrame(pipeline.predict_proba(bookings), index=bookings.index)
        results["max_probability"] = probabilities.max(axis=1)
        results = results.join(probabilities.add_prefix("responsibility_"))
    return results


def align_labels(assignments, ids):
    if set(assignments) != {"booking_id", "cluster"}:
        raise ValueError("Expected exactly the columns booking_id and cluster")
    labels = assignments.set_index("booking_id")["cluster"]
    if not labels.index.is_unique or set(labels.index) != set(ids):
        raise ValueError("Assignments must cover the complete frozen validation cohort exactly once")
    if labels.isna().any() or not pd.api.types.is_integer_dtype(labels.dtype) or (labels < 0).any():
        raise ValueError("Cluster IDs must be nonnegative integers")
    return labels.loc[ids]


def compare_hierarchical(assignments):
    frozen = read_json(FREEZE)
    population = open_population()
    if population.metadata != frozen["population"]:
        raise ValueError("The local population differs from the final comparison population")
    raw = population.load_development("validation")
    labels = align_labels(assignments, raw.index)
    references = {space: load_verified(frozen, path) for space, path in frozen["references"].items()}
    comparison = Comparison(raw, references, "validation")
    return {"algorithm": "hierarchical", "protocol": frozen["protocol"], "population": population.metadata["version"],
            "partition": "validation", "ordered_ids_sha256": digest_json(raw.index.tolist()),
            "panel": comparison.panel_metadata, "metrics": comparison.evaluate(labels), "sizes": cluster_sizes(labels)}


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    choices = parser.add_subparsers(dest="action", required=True)
    view = choices.add_parser("results", help="Show saved comparison and dashboard location")
    view.add_argument("--partition", choices=("validation", "test"), default="test")
    predict = choices.add_parser("assign", help="Assign one or more ordinary H2 booking records")
    predict.add_argument("--algorithm", required=True, choices=("kmeans", "gmm"))
    predict.add_argument("--role", choices=("baseline", "optimized"), default="optimized")
    predict.add_argument("--input", required=True, type=Path)
    predict.add_argument("--output", type=Path)
    compare = choices.add_parser("compare-hierarchical", help="Score external labels on shared validation rows")
    compare.add_argument("--input", required=True, type=Path)
    args = parser.parse_args(argv)
    with threadpool_limits(limits=THREADS):
        if args.action == "results":
            scores = pd.read_csv(SUMMARY)
            rows = scores.loc[scores.partition.eq(args.partition) & scores.space.isin(["primary", "no_history"])]
            print(rows[["algorithm", "role", "space", "silhouette", "davies_bouldin", "fit_seconds"]].to_string(index=False))
            print(f"\nDashboard: {(OUTPUT / 'index.html').resolve()}")
        elif args.action == "assign":
            pipeline, metadata = load_model(args.algorithm, args.role)
            bookings = pd.read_csv(args.input, usecols=metadata["sources"], dtype=str, keep_default_na=False)
            result = assign(pipeline, bookings)
            if args.output:
                result.to_csv(args.output, index=False, mode="x", lineterminator="\n")
            else:
                print(result.to_csv(index=False, lineterminator="\n"), end="")
        else:
            data = pd.read_csv(args.input, dtype={"booking_id": str})
            print(json.dumps(compare_hierarchical(data), indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
