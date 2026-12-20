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
#We read the combined comparison from Member 5 and the K-Means and GMM search from Member 4
hierarchy = clusters.parent / "member5"


# --- Read a results table ---
def read(path):
    with path.open(encoding="utf-8-sig", newline="") as source:
        #We read each row using the CSV column names
        return list(csv.DictReader(source))


# --- Write data the browser can read ---
def save(filename, variable, payload):
    #We turn the Python results into data the JavaScript pages can read
    content = json.dumps(payload, ensure_ascii=True, separators=(",", ":"))
    (here / filename).write_text(f"const {variable} = {content};\n", encoding="utf8")


# --- Collect model scores and charts ---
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
    #We copy the PCA figures so the GUI can show the team's original graphs
    for src in (lr/"05_pca_tradeoff.svg", outputs/"regression/ridge_rf/pca_ridge.png"):
        shutil.copyfile(src, plots/src.name)
    result = {}
    #We repeat the same steps for cancellation and room price
    for task in ("classification","regression"):
        folder = comparison/task
        test = outputs/"evaluation/supervised"/task
        metrics = {r["configuration"]:r for r in read(folder/"all_metrics.csv")}
        ranking = read(folder/"ranking.csv")
        final = {r["model_name"]:r for r in read(test/"test_results.csv")}
        #We check the same models appear in both sets of scores and only one was selected
        if set(metrics)!=set(final) or sum(r["selected_by_validation"]=="True" for r in final.values())!=1:
            raise ValueError(f"Inconsistent frozen results for {task}")
        for image in (test/"figures").glob("*.svg"):
            shutil.copyfile(image,plots/(task+"_"+image.name))
        result[task] = []
        # --- Match validation and test results by name ---
        #We match the results by model name in case the tables use different row orders
        for entry in ranking:
            name = entry["configuration"]
            row = metrics[name].copy()
            record = final[name]
            model_id = record["model_id"]
            row.update(id=model_id,selected=record["selected_by_validation"]=="True",test=record)
            if task=="classification" and not name.endswith("baseline"):
                summary=json.loads((root/row["source"]/"search_summary.json").read_text(encoding="utf8"))
                candidates=overview.get(model_id,summary)["candidates"]
                #We check the number of settings shown in the GUI agrees with the saved search
                if int(candidates)!=len(searches["Cancellation / "+name]):
                    raise ValueError("Candidate count mismatch for "+name)
                row.update(method=summary["method"], candidates=candidates, params=summary["best_params"])
            elif task=="regression":
                row["params"]=ast.literal_eval(row["settings"])
            result[task].append(row)
    # --- Read the PCA results ---
    #We get the recorded Ridge results for each number of PCA components
    report=(root/"docs/regression_milestone2.md").read_text(encoding="utf8")
    points=re.findall(r"^\| (\d+) \| ([\d.]+)% \| ([\d.]+) \|",report,re.M)
    if not points:
        raise ValueError("Missing recorded Ridge PCA experiment")
    #We read how many inputs the model expects from the team's preprocessing code
    schema = ast.parse((root/"src/preprocessing/classification/preprocessing.py").read_text(encoding="utf-8-sig"))
    predictors = next(ast.literal_eval(node.value) for node in schema.body
                      if isinstance(node, ast.Assign) and getattr(node.targets[0], "id", "")=="PREDICTOR_COLUMNS")
    result.update(predictors=len(predictors),lr=read(lr/"report_lr_representations.csv"),lrCurve=read(lr/"pca_component_tradeoff.csv"),
                  ridge=read(ridge/"pca_tradeoff.csv"),ridgeCurve=points,changes=read(ridge/"tuning_changes.csv"))
    return result


# --- Build the monthly hotel overview ---
def build():
    months = {}
    with (root / "data/raw/H2.csv").open(encoding="utf-8-sig") as source:
        for row in csv.DictReader(source):
            month = list(calendar.month_name).index(row["ArrivalDateMonth"])
            #We keep July 2015 separate from July 2016 by including the year in the key
            key = f"{row['ArrivalDateYear']}-{month:02d}"
            #Each month starts with 4 totals for bookings, cancellations, rates in cents and nights
            m = months.setdefault(key, [0, 0, 0, 0])
            m[0] += 1
            m[1] += int(row["IsCanceled"])
            m[2] += round(100 * float(row["ADR"]))
            m[3] += int(row["StaysInWeekendNights"]) + int(row["StaysInWeekNights"])
    #We save monthly totals for the overview so the browser does not have to read every booking
    save("months.js", "months", dict(sorted(months.items())))

    regression = read(comparison / "regression/ranking.csv")
    classification = read(comparison / "classification/ranking.csv")
    # --- Collect the settings each model tried ---
    searches = {}
    for model in regression:
        #We skip the baseline here because it had no tuning trials
        if model["status"] == "baseline":
            continue
        name = "ADR / " + model["configuration"]
        #The saved error has a minus sign so we reverse it to display a positive RMSE
        searches[name] = [[r["params"], -float(r["mean_test_rmse"]), r["mean_fit_time"]]
                          for r in read(root / model["source"])]
    for r in read(comparison / "classification/search_scores.csv"):
        name = "Cancellation / " + r["configuration"]
        searches.setdefault(name, []).append([r["params"], float(r["mean_test_score"]), r["mean_fit_time"]])
    for name, rows in searches.items():
        #We put the best score first using lower error for rate and higher F1 for cancellation
        rows.sort(key=lambda r: r[1], reverse=name.startswith("Cancellation"))
    for r in read(clusters / "search.csv"):
        name = "K-Means" if r["algorithm"] == "kmeans" else "GMM"
        searches.setdefault(name, []).append([r["id"],
            r["behaviour_reference_silhouette"], r["behaviour_reference_davies_bouldin"], r["fit_seconds"], r["id"]])
    # --- Add the hierarchical trials and pictures ---
    #We include the eligibility flag so we can tell which hierarchy trials passed the group size rule
    searches["Hierarchical"] = [
        [r["configuration"], r["silhouette"], r["davies_bouldin"],
         r["fit_seconds"], r["eligible"]] for r in read(hierarchy / "search.csv")]
    #We copy the tree and PCA pictures for both versions
    for image in hierarchy.glob("*.png"):
        (here / "hierarchy" / image.name).write_bytes(image.read_bytes())
    freeze = json.loads((clusters / "freeze.json").read_text(encoding="utf8"))["selection"]
    categories = {name: set() for name in ("Country","Meal","ReservedRoomType","MarketSegment",
                                           "DistributionChannel","CustomerType")}
    # --- Get the dropdown choices from training bookings ---
    #We use the training data to get the choices for the booking form
    with (root / "data/preprocessed/train.csv").open(encoding="utf-8-sig") as source:
        for row in csv.DictReader(source):
            for field, values in categories.items():
                values.add(row[field].strip())
    # --- Save the data for the GUI ---
    #We put the results together in reports.js so the pages can show them without rerunning experiments
    save("reports.js", "reports", dict(regression=regression, classification=classification,
         study=supervised_data(searches),
         searches=searches, selection=freeze["optimized"], rationale=freeze["rationale"],
         clusters=read(hierarchy / "comparison.csv"), sizes=read(hierarchy / "profiles.csv"),
         categories={k: sorted(v - {"", "NULL", "NA"}) for k,v in categories.items()}))


if __name__ == "__main__":
    build()
