"""Run the H2 development search and freeze its selected clustering pipelines."""

import argparse
from copy import deepcopy
from itertools import product
import json
import platform
from tempfile import NamedTemporaryFile
from time import perf_counter
import warnings

import joblib
import numpy as np
import pandas as pd
import sklearn
from sklearn.metrics import adjusted_rand_score, pairwise_distances
from threadpoolctl import threadpool_limits

from src.clustering.evaluation import cluster_sizes, internal_metrics, membership_uncertainty
from src.clustering.experiments import CONFIG, ESTIMATORS
from src.clustering.phase2_stability import cluster_alignment, group_subsample
from src.preprocessing.clustering.phase2_features import no_history_reference, variants
from src.preprocessing.clustering.population import ROOT, Population, build_population, digest_json, fingerprint, panel
from src.preprocessing.clustering.transformers import BookingPreprocessor


OUTPUT = ROOT / "outputs/clustering/final"
ARTIFACTS = ROOT / "artifacts/clustering/final"
POPULATION = ROOT / "data/preprocessed/clustering/final-reproduction"
PROTOCOL = "h2-clustering-final-v1"
SEED = 42
THREADS = 2
PANEL_SIZE = 3000
BASELINES = {"kmeans": "kmeans-mixed-4-lloyd-10", "gmm": "gmm-numeric-4-diag-0.001-2"}


def write_result(path, writer):
    """Publish only complete output files, including when a run is interrupted."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(mode="w", suffix=".tmp", dir=path.parent, encoding="utf-8", newline="",
                            delete=False) as stage:
        temp = path.parent / stage.name
        try:
            writer(stage)
        except BaseException:
            stage.close()
            temp.unlink(missing_ok=True)
            raise
    temp.replace(path)


def write_json(path, data):
    write_result(path, lambda out: out.write(json.dumps(data, indent=2, ensure_ascii=False, allow_nan=False) + "\n"))


def write_csv(path, data, index=False):
    write_result(path, lambda out: data.to_csv(out, index=index, lineterminator="\n", float_format="%.12g"))


def representations():
    phase1 = json.loads(CONFIG.read_text(encoding="utf-8"))
    options = variants(phase1["baseline"])
    references = {"primary": phase1["reference"], "no_history": no_history_reference(phase1["reference"])}
    bounded = deepcopy(references["no_history"])
    bounded["name"] = "bounded"
    seasonal = deepcopy(bounded)
    seasonal["name"] = "seasonal"
    seasonal["features"].append({"name": "ArrivalMonth", "weight": .25, "normalize_cycle": True})
    for spec in seasonal["features"]:
        if spec["name"] in {"LeadTime", "MarketSegment", "CustomerType"}:
            spec["weight"] = .25
    reduced = dict(deepcopy(options["history_none"]), name="pca90", drop_constants=True,
                   pca={"n_components": .90})
    compact = next(run["preprocessing"] for run in phase1["smoke_runs"] if run["algorithm"] == "gmm")
    native = {name: options[name] for name in ("mixed", "history_none", "history_bounded", "lead_raw")}
    native.update(bounded=bounded, seasonal=seasonal, pca90=reduced, numeric=deepcopy(compact))
    return native, references


def configuration(algorithm, space, k, covariance="diag", reg=.01, starts=None, solver="lloyd", init=None):
    if algorithm == "kmeans":
        starts = 10 if starts is None else starts
        init = init or "k-means++"
        name = f"kmeans-{space}-{k}-{solver}-{starts}"
        if init != "k-means++":
            name += f"-{init}"
        params = dict(n_clusters=k, n_init=starts, init=init, algorithm=solver, max_iter=300, tol=1e-4)
    else:
        starts = 2 if starts is None else starts
        init = init or "kmeans"
        name = f"gmm-{space}-{k}-{covariance}-{reg:g}-{starts}"
        if init != "kmeans":
            name += f"-{init}"
        params = dict(n_components=k, covariance_type=covariance, reg_covar=reg, n_init=starts,
                      init_params=init, max_iter=200, tol=.001)
    return dict(id=name, algorithm=algorithm, representation=space, k=k,
                parameters=dict(params, random_state=SEED))


def grid():
    for space in ("mixed", "history_none", "history_bounded", "bounded", "seasonal", "pca90"):
        for k in range(1 if space == "mixed" else 2, 9):
            yield configuration("kmeans", space, k)
    yield configuration("kmeans", "lead_raw", 4)
    yield configuration("gmm", "numeric", 4, reg=.001)
    for space, k, covariance in product(("numeric", "history_none", "bounded", "pca90"), range(2, 7),
                                         ("diag", "tied", "full", "spherical")):
        yield configuration("gmm", space, k, covariance, reg=.02)


def open_population():
    original = POPULATION.parent / "h2-987be5f609f33094"
    try:
        return Population.open(ROOT, original)
    except (PermissionError, FileNotFoundError):
        return build_population(ROOT, POPULATION)


def provenance():
    names = ("final_study", "evaluation", "experiments", "phase2_stability")
    paths = [*(ROOT / "src/clustering" / f"{name}.py" for name in names),
             *sorted((ROOT / "src/preprocessing/clustering").glob("*.py")), CONFIG,
             ROOT / "src/preprocessing/shared.py"]
    return {"files": {p.relative_to(ROOT).as_posix(): fingerprint(p) for p in paths},
            "versions": {"python": platform.python_version(), "numpy": np.__version__, "pandas": pd.__version__,
                         "scikit-learn": sklearn.__version__, "joblib": joblib.__version__}, "threads": THREADS}


def scores(values, labels, ids, space, panel_ids, cached=None):
    X = pd.DataFrame(values, index=ids)
    metrics, _ = internal_metrics(X, labels, panel_ids, population=space[0], space=space[1], panel_distances=cached)
    return {metric["metric"]: metric["value"] for metric in metrics}


class Comparison:
    """One ordered scoring population and fixed train-fitted reference geometries."""

    def __init__(self, raw, references, partition):
        self.raw = raw
        self.partition = partition
        self.panel, self.panel_metadata = panel(raw.index, PANEL_SIZE, SEED)
        self.references = references
        self.matrices, self.distances = {}, {}
        for name, transformer in references.items():
            matrix = pd.DataFrame(transformer.transform(raw), index=raw.index)
            self.matrices[name] = matrix
            dist = pairwise_distances(matrix.loc[self.panel])
            self.distances[name] = pd.DataFrame(dist, index=self.panel, columns=self.panel)

    def evaluate(self, labels):
        return {name: scores(matrix, labels, self.raw.index, (self.partition, name), self.panel, self.distances[name])
                for name, matrix in self.matrices.items()}


def fit_model(config, matrix):
    model = ESTIMATORS[config["algorithm"]](**config["parameters"])
    begin = perf_counter()
    with warnings.catch_warnings(record=True) as captured:
        warnings.simplefilter("always")
        model.fit(matrix)
    return model, perf_counter() - begin, [str(w.message) for w in captured]


def model_details(model, fit, evaluation):
    details = {"iterations": int(model.n_iter_)}
    if hasattr(model, "inertia_"):
        return dict(details, inertia=float(model.inertia_), converged=bool(model.n_iter_ < model.max_iter))
    probability = pd.DataFrame(model.predict_proba(evaluation))
    _, uncertainty = membership_uncertainty(probability)
    return dict(details, converged=bool(model.converged_), bic=float(model.bic(fit)), aic=float(model.aic(fit)),
                fit_log_likelihood=float(model.score(fit)), evaluation_log_likelihood=float(model.score(evaluation)),
                mean_max_probability=uncertainty["mean_max_probability"],
                uncertain_share=uncertainty["share_max_probability_below_0_8"],
                mean_entropy=uncertainty["mean_normalized_entropy"], min_weight=float(model.weights_.min()))


class Development:
    def __init__(self):
        self.population = open_population()
        self.fit = self.population.load_development("fit")
        self.validation = self.population.load_development("validation")
        self.native, reference = representations()
        self.references = {name: BookingPreprocessor(spec).fit(self.fit) for name, spec in reference.items()}
        self.comparison = Comparison(self.validation, self.references, "validation")
        self.cache = {}
        self.provenance = provenance()
        self.study = {"protocol": PROTOCOL, "population": self.population.metadata, "provenance": self.provenance,
                      "validation_panel": self.comparison.panel_metadata, "representations": self.native,
                      "references": reference}
        self.key = digest_json(self.study)

    def prepared(self, name):
        if name not in self.cache:
            start = perf_counter()
            prep = BookingPreprocessor(self.native[name]).fit(self.fit)
            X, Y = prep.transform(self.fit), prep.transform(self.validation)
            self.cache[name] = prep, X, Y, perf_counter() - start
        return self.cache[name]

    def run(self, config):
        path = OUTPUT / "runs" / f"{config['id']}.json"
        if path.exists():
            prior = json.loads(path.read_text(encoding="utf-8"))
            if prior["study_key"] == self.key and prior["status"] != "failed":
                return prior
        record = dict(config, study_key=self.key, status="completed")
        try:
            prep, X, Y, prep_time = self.prepared(config["representation"])
            model, fit_seconds, captured = fit_model(config, X)
            start = perf_counter()
            labels = pd.Series(model.predict(Y), index=self.validation.index)
            common = self.comparison.evaluate(labels)
            sizes = cluster_sizes(labels)
            details = model_details(model, X, Y)
            record.update(common=common, sizes=sizes, min_share=min(s["share"] for s in sizes),
                          occupied=len(sizes), preprocessor_warnings=prep.fit_warnings_, warnings=captured,
                          fit_seconds=fit_seconds, preprocessing_seconds=prep_time, dimensions=X.shape[1],
                          scoring_seconds=perf_counter() - start, **details)
        except (ValueError, FloatingPointError, np.linalg.LinAlgError) as error:
            record.update(status="failed", error=str(error))
        if path.exists() and prior["study_key"] != self.key:
            write_json(OUTPUT / "superseded" / prior["study_key"][:12] / path.name, prior)
        write_json(path, record)
        print(config["id"], record.get("common", {}).get("no_history"), record.get("error", ""), flush=True)
        return record

    def records(self):
        rows = (json.loads(p.read_text(encoding="utf-8")) for p in sorted((OUTPUT / "runs").glob("*.json")))
        return [row for row in rows if row["study_key"] == self.key]

    def export(self):
        result = []
        for row in self.records():
            flat = {key: value for key, value in row.items() if key not in {"common", "study_key"}}
            flat.update({f"{space}_{metric}": value for space, values in row.get("common", {}).items()
                         for metric, value in values.items()})
            for key, value in flat.items():
                if isinstance(value, (dict, list)):
                    flat[key] = json.dumps(value, ensure_ascii=False)
            result.append(flat)
        write_csv(OUTPUT / "search.csv", pd.DataFrame(result))

    def stability(self, row):
        config = {key: row[key] for key in ("id", "algorithm", "representation", "k", "parameters")}
        name = config["representation"]
        _, X, Y, _ = self.prepared(name)
        anchor_model, _, _ = fit_model(config, X)
        anchor = pd.Series(anchor_model.predict(Y), index=self.validation.index)
        lineage = self.population.membership.set_index("booking_id").loc[self.fit.index]
        records = []
        for kind in ("initialization", "group_subsample"):
            for seed in (17, 31, 73, 101):
                spec = deepcopy(config)
                if kind == "initialization":
                    spec["parameters"]["random_state"] = seed
                    train, validation = X, Y
                else:
                    subset = group_subsample(self.fit, lineage, seed)
                    prep = BookingPreprocessor(self.native[name]).fit(subset)
                    train, validation = prep.transform(subset), prep.transform(self.validation)
                model, elapsed, captured = fit_model(spec, train)
                labels = pd.Series(model.predict(validation), index=anchor.index)
                alignment = cluster_alignment(anchor, labels)
                records.append({"id": row["id"], "kind": kind, "seed": seed, "fit_rows": len(train),
                                "ari": float(adjusted_rand_score(anchor, labels)),
                                "min_jaccard": min(item["jaccard"] for item in alignment),
                                "fit_seconds": elapsed, "warnings": captured, "matches": alignment})
        return records


def eligible(row):
    return (row.get("converged") and row["k"] == row["occupied"] and row["min_share"] >= .03
            and all(space["silhouette"] is not None for space in row["common"].values()))


def geometric_rank(row):
    no_history, primary = (row["common"][key] for key in ("no_history", "primary"))
    return min(no_history["silhouette"], primary["silhouette"]), -max(no_history["davies_bouldin"], primary["davies_bouldin"])


def refine(study):
    rows = [r for r in study.records() if eligible(r)]
    for space in ("numeric", "history_none", "bounded", "pca90"):
        options = [r for r in rows if r["algorithm"] == "gmm" and r["representation"] == space
                   and r["parameters"]["reg_covar"] == .02 and r["parameters"]["n_init"] == 2]
        if not options:
            continue
        for r in {r["id"]: r for r in (max(options, key=geometric_rank), min(options, key=lambda r: r["bic"]))}.values():
            covariance = r["parameters"]["covariance_type"]
            for reg in (.005, .05, .15):
                study.run(configuration("gmm", space, r["k"], covariance, reg, starts=4))
            study.run(configuration("gmm", space, r["k"], covariance, .02, starts=4, init="k-means++"))
    for space in ("mixed", "history_none", "history_bounded", "bounded", "seasonal", "pca90"):
        options = [r for r in rows if r["algorithm"] == "kmeans" and r["representation"] == space
                   and r["parameters"]["n_init"] == 10 and r["parameters"]["algorithm"] == "lloyd"]
        if options:
            k = max(options, key=geometric_rank)["k"]
            study.run(configuration("kmeans", space, k, starts=25))
            study.run(configuration("kmeans", space, k, solver="elkan"))
            study.run(configuration("kmeans", space, k, starts=10, init="random"))


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("search", "refine", "stability"))
    parser.add_argument("ids", nargs="*")
    args = parser.parse_args(argv)
    with threadpool_limits(limits=THREADS):
        study = Development()
        write_json(OUTPUT / "development_protocol.json", study.study)
        if args.stage == "search":
            for config in grid():
                study.run(config)
        elif args.stage == "refine":
            refine(study)
        else:
            rows = {r["id"]: r for r in study.records() if r["status"] == "completed"}
            for identifier in args.ids:
                path = OUTPUT / "stability" / f"{identifier}.json"
                if path.exists() and json.loads(path.read_text(encoding="utf-8"))["study_key"] == study.key:
                    continue
                write_json(path, {"study_key": study.key, "runs": study.stability(rows[identifier])})
                print(identifier, "stability complete", flush=True)
        study.export()


if __name__ == "__main__":
    main()
