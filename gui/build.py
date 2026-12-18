"""Refresh the offline GUI from reviewed aggregate outputs, without exporting guest records."""
import calendar
import csv
import json
from pathlib import Path

here = Path(__file__).resolve().parent
root = here.parent
outputs = root / "outputs"
comparison = outputs / "supervised_comparison"
clusters = outputs / "clustering/completion"
hierarchy = clusters.parent / "member5"


def read(path):
    with path.open(encoding="utf-8-sig", newline="") as source:
        return list(csv.DictReader(source))


def save(filename, variable, payload):
    content = json.dumps(payload, ensure_ascii=True, separators=(",", ":"))
    (here / filename).write_text(f"const {variable} = {content};\n", encoding="utf8")


def supervised_data(searches):
    """Join only saved aggregates and publish figures outside the static mounts."""
    import ast
    import re
    import shutil

    lr = outputs / "classification/milestone2/comparison"
    ridge = comparison / "regression"
    overview = {r["id"]:r for r in read(lr / "search_overview.csv")}
    plots = here / "plots"
    plots.mkdir(exist_ok=True)
    for src in (lr/"05_pca_tradeoff.svg", outputs/"regression/ridge_rf/pca_ridge.png"):
        shutil.copyfile(src, plots/src.name)
    result = {}
    for task in ("classification","regression"):
        folder = comparison/task
        test = outputs/"evaluation/supervised"/task
        metrics = {r["configuration"]:r for r in read(folder/"all_metrics.csv")}
        ranking = read(folder/"ranking.csv")
        final = {r["model_name"]:r for r in read(test/"test_results.csv")}
        if set(metrics)!=set(final) or sum(r["selected_by_validation"]=="True" for r in final.values())!=1:
            raise ValueError(f"Inconsistent frozen results for {task}")
        for image in (test/"figures").glob("*.svg"):
            shutil.copyfile(image,plots/(task+"_"+image.name))
        result[task] = []
        for entry in ranking:
            name = entry["configuration"]
            row = metrics[name].copy()
            record = final[name]
            model_id = record["model_id"]
            row.update(id=model_id,selected=record["selected_by_validation"]=="True",test=record)
            if task=="classification" and not name.endswith("baseline"):
                summary=json.loads((root/row["source"]/"search_summary.json").read_text(encoding="utf8"))
                candidates=overview.get(model_id,summary)["candidates"]
                if int(candidates)!=len(searches["Cancellation / "+name]):
                    raise ValueError("Candidate count mismatch for "+name)
                row.update(method=summary["method"], candidates=candidates, params=summary["best_params"])
            elif task=="regression":
                row["params"]=ast.literal_eval(row["settings"])
            result[task].append(row)
    report=(root/"docs/regression_milestone2.md").read_text(encoding="utf8")
    points=re.findall(r"^\| (\d+) \| ([\d.]+)% \| ([\d.]+) \|",report,re.M)
    if not points:
        raise ValueError("Missing recorded Ridge PCA experiment")
    schema = ast.parse((root/"src/preprocessing/classification/preprocessing.py").read_text(encoding="utf-8-sig"))
    predictors = next(ast.literal_eval(node.value) for node in schema.body
                      if isinstance(node, ast.Assign) and getattr(node.targets[0], "id", "")=="PREDICTOR_COLUMNS")
    result.update(predictors=len(predictors),lr=read(lr/"report_lr_representations.csv"),lrCurve=read(lr/"pca_component_tradeoff.csv"),
                  ridge=read(ridge/"pca_tradeoff.csv"),ridgeCurve=points,changes=read(ridge/"tuning_changes.csv"))
    return result


def build():
    months = {}
    with (root / "data/raw/H2.csv").open(encoding="utf-8-sig") as source:
        for row in csv.DictReader(source):
            month = list(calendar.month_name).index(row["ArrivalDateMonth"])
            key = f"{row['ArrivalDateYear']}-{month:02d}"
            m = months.setdefault(key, [0, 0, 0, 0])
            m[0] += 1
            m[1] += int(row["IsCanceled"])
            m[2] += round(100 * float(row["ADR"]))
            m[3] += int(row["StaysInWeekendNights"]) + int(row["StaysInWeekNights"])
    save("months.js", "months", dict(sorted(months.items())))

    regression = read(comparison / "regression/ranking.csv")
    classification = read(comparison / "classification/ranking.csv")
    searches = {}
    for model in regression:
        if model["status"] == "baseline":
            continue
        name = "ADR / " + model["configuration"]
        searches[name] = [[r["params"], -float(r["mean_test_rmse"]), r["mean_fit_time"]]
                          for r in read(root / model["source"])]
    for r in read(comparison / "classification/search_scores.csv"):
        name = "Cancellation / " + r["configuration"]
        searches.setdefault(name, []).append([r["params"], float(r["mean_test_score"]), r["mean_fit_time"]])
    for name, rows in searches.items():
        rows.sort(key=lambda r: r[1], reverse=name.startswith("Cancellation"))
    for r in read(clusters / "search.csv"):
        name = "K-Means" if r["algorithm"] == "kmeans" else "GMM"
        searches.setdefault(name, []).append([r["id"],
            r["behaviour_reference_silhouette"], r["behaviour_reference_davies_bouldin"], r["fit_seconds"], r["id"]])
    searches["Hierarchical"] = [
        [r["configuration"], r["silhouette"], r["davies_bouldin"],
         r["fit_seconds"], r["eligible"]] for r in read(hierarchy / "search.csv")]
    for image in hierarchy.glob("*.png"):
        (here / "hierarchy" / image.name).write_bytes(image.read_bytes())
    freeze = json.loads((clusters / "freeze.json").read_text(encoding="utf8"))["selection"]
    categories = {name: set() for name in ("Country","Meal","ReservedRoomType","MarketSegment",
                                           "DistributionChannel","CustomerType")}
    with (root / "data/preprocessed/train.csv").open(encoding="utf-8-sig") as source:
        for row in csv.DictReader(source):
            for field, values in categories.items():
                values.add(row[field].strip())
    save("reports.js", "reports", dict(regression=regression, classification=classification,
         study=supervised_data(searches),
         searches=searches, selection=freeze["optimized"], rationale=freeze["rationale"],
         clusters=read(hierarchy / "comparison.csv"), sizes=read(hierarchy / "profiles.csv"),
         categories={k: sorted(v - {"", "NULL", "NA"}) for k,v in categories.items()}))


if __name__ == "__main__":
    build()
