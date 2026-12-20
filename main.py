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

# --- What the booking form needs to send ---
# One manual booking supplies all predictors except date parts derived below.
DATE_PARTS = {"ArrivalDateYear", "ArrivalDateMonth", "ArrivalDateDayOfMonth"}
#We ask for one arrival date instead of asking the user to type the year, month and day separately
INPUTS = (set(PREDICTOR_COLUMNS) - DATE_PARTS) | {"Arrival"}
CATEGORIES = {"Meal", "Country", "MarketSegment", "DistributionChannel",
              "ReservedRoomType", "CustomerType"}
#Both models have to accept the same set of fields for one booking to work with both
if set(PREDICTOR_COLUMNS) != set(reg.PREDICTOR_COLUMNS):
    raise RuntimeError("Reconcile the supervised input schemas before launching.")


# --- Check one reservation ---
def booking(values):
    """Validate a single sample. Reject target fields and unexpected inputs."""
    #We reject extra fields like ADR or IsCanceled because these are the answers we want to predict
    if set(values) != INPUTS:
        raise ValueError("Provide exactly the booking fields shown in the form.")
    row = {k: v.strip() for k, v in values.items()}
    #pop takes Arrival out of the row so we can split it into the date fields the models expect
    arrival = date.fromisoformat(row.pop("Arrival"))
    #We keep the year within the years covered by our hotel data
    if not 2015 <= arrival.year <= 2017:
        raise ValueError("Select an arrival year from 2015 to 2017.")
    for key, val in row.items():
        #We allow text for choices like country and room type
        if key in CATEGORIES:
            if not val or len(val) > 50 or not all(c.isalnum() or c in " /-." for c in val):
                raise ValueError(f"Check the value for {key}.")
        #We use the same missing markers for blank fields as the ones used during training
        elif key in {"Agent", "Company"} and not val:
            row[key] = "NULL"
        elif key == "Children" and not val:
            row[key] = "NA"
        #If the week is blank we get it from the arrival date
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
    # --- Check the stay and guest count ---
    #We need at least one night to estimate the price per night
    if not int(row["StaysInWeekendNights"]) + int(row["StaysInWeekNights"]):
        raise ValueError("Enter at least one night for a room rate prediction.")
    #We check for at least one known guest even if the child count is missing
    if not any(int(row[k]) for k in ("Adults", "Children", "Babies") if row[k] != "NA"):
        raise ValueError("Enter at least one guest.")
    row.update(ArrivalDateYear=str(arrival.year),
               ArrivalDateMonth=calendar.month_name[arrival.month],
               ArrivalDateDayOfMonth=str(arrival.day))
    #The brackets around row give us a table with 1 booking and 23 columns
    return pd.DataFrame([row], columns=PREDICTOR_COLUMNS)


# --- Load the saved prediction models ---
def load_models():
    models = {}
    #We load each saved model together with the steps that prepare its inputs
    for task in ("regression", "classification"):
        path = STORE / (task + ".joblib")
        if not path.exists():
            continue
        # Only load locally generated files at fixed paths, never client uploads.
        saved = joblib.load(path)
        #We stop if the saved model was prepared using a different ranking
        if saved["ranking"] != leaders():
            raise RuntimeError("Ranking changed. Review selection and run prepare_gui.py.")
        models[task] = saved["pipeline"]
    return models


# --- What happens when the app opens and closes ---
@asynccontextmanager
#FastAPI runs the part before yield once at startup so we can reuse the models for every booking
async def lifespan(server):
    server.state.models = load_models()
    from src.clustering.completion import load_descriptive_model, ARTIFACTS
    server.state.segments = {}
    #If we have the saved clustering models we can also show K-Means and GMM groups for a new booking
    if (ARTIFACTS / "manifest.json").exists():
        server.state.segments = {a:load_descriptive_model(a) for a in ("kmeans","gmm")}
    yield
    #The part after yield runs when we close the server
    server.state.models.clear()


app = FastAPI(lifespan=lifespan, docs_url=None, redoc_url=None)
app.add_middleware(TrustedHostMiddleware, allowed_hosts=["localhost", "127.0.0.1"])


# --- Tell the page which models are ready ---
#The page asks this address which models loaded before showing Models ready
@app.get("/api/status")
def status():
    return {"loaded": sorted(app.state.models)}


# --- Predict the room rate and cancellation ---
#The Predict booking button sends the form values here
@app.post("/api/predict")
def predict(values: dict[str, str]):
    models = app.state.models
    #503 tells the page that the server cannot predict until both models are loaded
    if len(models) != 2:
        raise HTTPException(503, "Run prepare_gui.py and restart the application.")
    try:
        #We check the booking before passing the same booking to both models
        frame = booking(values)
        #We put the columns in the order the regression model expects and take the first booking's rate
        rate = float(models["regression"].predict(frame[reg.PREDICTOR_COLUMNS])[0])
        classifier = models["classification"]
        #Class 1 means canceled so we find its column in the probabilities returned by the model
        probability = float(classifier.predict_proba(frame)[0, list(classifier.classes_).index(1)])
        #predict gives us the actual yes or no decision to display
        canceled = bool(classifier.predict(frame)[0])
    #422 lets us send the reason back to the form when a value is invalid
    except ValueError as exc:
        raise HTTPException(422, str(exc)) from exc
    if not math.isfinite(rate) or not 0 <= probability <= 1:
        raise HTTPException(500, "Invalid model output.")
    segments = getattr(app.state, "segments", {})
    extra = {}
    # --- Add the booking groups to the result ---
    #The hierarchy is shown in the analysis page while these 2 methods can assign a new booking here
    if segments:
        from src.preprocessing.clustering.feature_contract import CORE_SOURCES, OPTIONAL_SOURCES
        raw = frame.loc[:, list(CORE_SOURCES + OPTIONAL_SOURCES)]
        extra["kmeans"] = int(segments["kmeans"].predict(raw)[0])
        extra["gmm"] = int(segments["gmm"].predict(raw)[0])
        #GMM gives a probability for each timing group which is different from the chance of cancellation
        extra["membership"] = segments["gmm"].predict_proba(raw)[0].tolist()
    #We send back the nightly rate rounded to cents along with the decision, probability and any extra groups
    return {**extra, "adr": round(rate, 2), "canceled": canceled, "probability": probability}


# --- Open the clustering report ---
# Serve only the UI and published reports, never data splits or fitted models.
#Both report links open the same clustering document
@app.get("/docs/clustering/completion_report.md")
@app.get("/docs/clustering/report.md")
def report():
    return FileResponse(ROOT / "docs/clustering/report.md")


# --- Open the cluster explorer ---
#The explorer opens the detailed results saved by Member 4
@app.get("/outputs/clustering/completion/index.html")
def explorer():
    return FileResponse(ROOT / "outputs/clustering/completion/index.html")


# --- Make the GUI and charts available ---
#We make the pages and figures available to the browser and keep the fitted files on the laptop
app.include_router(clustering_evidence_router)
for folder in ("figures", "supervised_comparison", "clustering/completion/figures", "clustering/report/figures"):
    app.mount("/outputs/" + folder, StaticFiles(directory=ROOT / "outputs" / folder))
app.mount("/", StaticFiles(directory=ROOT / "gui", html=True))


#127.0.0.1 points to this laptop and 8382 is the port used by the browser version
URL = "http://127.0.0.1:8382/"


# --- Check if the app is already running ---
def running():
    try:
        #This checks if the server answers even if the list of loaded models is empty
        with urlopen(URL + "api/status", timeout=1) as response:
            return b'"loaded"' in response.read()
    except OSError:
        return False


# --- Open the browser when the server is ready ---
def open_browser():
    #We wait for the server to answer before opening the page
    for _ in range(120):
        if running():
            webbrowser.open(URL)
            return
        time.sleep(.5)


# --- Start the local server ---
if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--no-browser", action="store_true")
    args = parser.parse_args()
    if not args.no_browser:
        #We reuse the running app to avoid starting a second server on the same port
        if running():
            webbrowser.open(URL)
            raise SystemExit(0)
        Thread(target=open_browser, daemon=True).start()
    #Uvicorn runs our FastAPI app and listens for requests from this laptop
    uvicorn.run(app, host="127.0.0.1", port=8382, access_log=False)
