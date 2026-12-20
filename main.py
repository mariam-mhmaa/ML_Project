"""Local City Hotel demo. Start with python main.py after prepare_gui.py."""
from contextlib import asynccontextmanager
from datetime import date
import argparse
import calendar
import math
from threading import Thread
import time
from urllib.request import urlopen
import webbrowser

from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from starlette.middleware.trustedhost import TrustedHostMiddleware
import joblib
import pandas as pd
import uvicorn

from prepare_gui import ROOT, STORE, leaders, reg
from gui.clustering_evidence import router as clustering_evidence_router
from src.preprocessing.classification.preprocessing import PREDICTOR_COLUMNS

# One manual booking supplies all predictors except date parts derived below.
DATE_PARTS = {"ArrivalDateYear", "ArrivalDateMonth", "ArrivalDateDayOfMonth"}
INPUTS = (set(PREDICTOR_COLUMNS) - DATE_PARTS) | {"Arrival"}
CATEGORIES = {"Meal", "Country", "MarketSegment", "DistributionChannel",
              "ReservedRoomType", "CustomerType"}
if set(PREDICTOR_COLUMNS) != set(reg.PREDICTOR_COLUMNS):
    raise RuntimeError("Reconcile the supervised input schemas before launching.")


def booking(values):
    """Validate a single sample. Reject target fields and unexpected inputs."""
    if set(values) != INPUTS:
        raise ValueError("Provide exactly the booking fields shown in the form.")
    row = {k: v.strip() for k, v in values.items()}
    arrival = date.fromisoformat(row.pop("Arrival"))
    if not 2015 <= arrival.year <= 2017:
        raise ValueError("Select an arrival year from 2015 to 2017.")
    for key, val in row.items():
        if key in CATEGORIES:
            if not val or len(val) > 50 or not all(c.isalnum() or c in " /-." for c in val):
                raise ValueError(f"Check the value for {key}.")
        elif key in {"Agent", "Company"} and not val:
            row[key] = "NULL"
        elif key == "Children" and not val:
            row[key] = "NA"
        elif key == "ArrivalDateWeekNumber" and not val:
            row[key] = str(arrival.isocalendar().week)
        elif not val.isascii() or not val.isdigit() or len(val) > 6:
            raise ValueError(f"Enter a nonnegative whole number for {key}.")
        else:
            row[key] = str(int(val))
    if not 1 <= int(row["ArrivalDateWeekNumber"]) <= 53:
        raise ValueError("Week number must be between 1 and 53.")
    if row["IsRepeatedGuest"] not in ("0", "1"):
        raise ValueError("Choose yes or no for repeat guest.")
    if not int(row["StaysInWeekendNights"]) + int(row["StaysInWeekNights"]):
        raise ValueError("Enter at least one night for a room rate prediction.")
    if not any(int(row[k]) for k in ("Adults", "Children", "Babies") if row[k] != "NA"):
        raise ValueError("Enter at least one guest.")
    row.update(ArrivalDateYear=str(arrival.year),
               ArrivalDateMonth=calendar.month_name[arrival.month],
               ArrivalDateDayOfMonth=str(arrival.day))
    return pd.DataFrame([row], columns=PREDICTOR_COLUMNS)


def load_models():
    models = {}
    for task in ("regression", "classification"):
        path = STORE / (task + ".joblib")
        if not path.exists():
            continue
        # Only load locally generated files at fixed paths, never client uploads.
        saved = joblib.load(path)
        if saved["ranking"] != leaders():
            raise RuntimeError("Ranking changed. Review selection and run prepare_gui.py.")
        models[task] = saved["pipeline"]
    return models


@asynccontextmanager
async def lifespan(server):
    server.state.models = load_models()
    from src.clustering.completion import load_descriptive_model, ARTIFACTS
    server.state.segments = {}
    if (ARTIFACTS / "manifest.json").exists():
        server.state.segments = {a:load_descriptive_model(a) for a in ("kmeans","gmm")}
    yield
    server.state.models.clear()


app = FastAPI(lifespan=lifespan, docs_url=None, redoc_url=None)
app.add_middleware(TrustedHostMiddleware, allowed_hosts=["localhost", "127.0.0.1"])


@app.get("/api/status")
def status():
    return {"loaded": sorted(app.state.models)}


@app.post("/api/predict")
def predict(values: dict[str, str]):
    models = app.state.models
    if len(models) != 2:
        raise HTTPException(503, "Run prepare_gui.py and restart the application.")
    try:
        frame = booking(values)
        rate = float(models["regression"].predict(frame[reg.PREDICTOR_COLUMNS])[0])
        classifier = models["classification"]
        probability = float(classifier.predict_proba(frame)[0, list(classifier.classes_).index(1)])
        canceled = bool(classifier.predict(frame)[0])
    except ValueError as exc:
        raise HTTPException(422, str(exc)) from exc
    if not math.isfinite(rate) or not 0 <= probability <= 1:
        raise HTTPException(500, "Invalid model output.")
    segments = getattr(app.state, "segments", {})
    extra = {}
    if segments:
        from src.preprocessing.clustering.feature_contract import CORE_SOURCES, OPTIONAL_SOURCES
        raw = frame.loc[:, list(CORE_SOURCES + OPTIONAL_SOURCES)]
        extra["kmeans"] = int(segments["kmeans"].predict(raw)[0])
        extra["gmm"] = int(segments["gmm"].predict(raw)[0])
        extra["membership"] = segments["gmm"].predict_proba(raw)[0].tolist()
    return {**extra, "adr": round(rate, 2), "canceled": canceled, "probability": probability}


# Serve only the UI and published reports, never data splits or fitted models.
@app.get("/docs/clustering/completion_report.md")
@app.get("/docs/clustering/report.md")
def report():
    return FileResponse(ROOT / "docs/clustering/report.md")


@app.get("/outputs/clustering/completion/index.html")
def explorer():
    return FileResponse(ROOT / "outputs/clustering/completion/index.html")


app.include_router(clustering_evidence_router)
for folder in ("figures", "supervised_comparison", "clustering/completion/figures", "clustering/report/figures"):
    app.mount("/outputs/" + folder, StaticFiles(directory=ROOT / "outputs" / folder))
app.mount("/", StaticFiles(directory=ROOT / "gui", html=True))


URL = "http://127.0.0.1:8382/"


def running():
    try:
        with urlopen(URL + "api/status", timeout=1) as response:
            return b'"loaded"' in response.read()
    except OSError:
        return False


def open_browser():
    for _ in range(120):
        if running():
            webbrowser.open(URL)
            return
        time.sleep(.5)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--no-browser", action="store_true")
    args = parser.parse_args()
    if not args.no_browser:
        if running():
            webbrowser.open(URL)
            raise SystemExit(0)
        Thread(target=open_browser, daemon=True).start()
    uvicorn.run(app, host="127.0.0.1", port=8382, access_log=False)
