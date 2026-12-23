import os
import json
import time
import uuid
from pathlib import Path
from contextlib import asynccontextmanager

import pandas as pd
import mlflow
import mlflow.sklearn

from fastapi import FastAPI, Request
from fastapi.responses import HTMLResponse, Response
from prometheus_client import generate_latest, CONTENT_TYPE_LATEST

from schemas import CustomerFeatures, PredictionResponse, Feedback
from metrics import PREDICTIONS_TOTAL, PREDICTION_DURATION


# --------------------------------------------------
# 1. CONFIGURATION
# --------------------------------------------------

mlflow.set_tracking_uri(
    os.getenv("MLFLOW_TRACKING_URI", "http://localhost:5000")
)

HELP_DATA_PATH = Path(__file__).resolve().parent / "help_data"


# --------------------------------------------------
# 2. LOAD MODEL
# --------------------------------------------------

@asynccontextmanager
async def lifespan(app: FastAPI):

    app.state.model = mlflow.sklearn.load_model(
        "models:/DataProphet@production"
    )

    yield


app = FastAPI(lifespan=lifespan)


# --------------------------------------------------
# 3. HEALTH CHECK
# --------------------------------------------------

@app.get("/health")
def health_check():
    return {"status": "ok"}


# --------------------------------------------------
# 4. HOME PAGE
# --------------------------------------------------

@app.get("/")
def get_html():

    with open("index.html", "r") as file:
        contenu = file.read()

    return HTMLResponse(content=contenu)


# --------------------------------------------------
# 5. PREDICTION ENDPOINT
# --------------------------------------------------

@app.post("/api/predict")
def predict(request: Request, feature: CustomerFeatures):

    model = request.app.state.model

    data = {
        "genre_bota": [feature.genre_bota],
        "espece": [feature.espece],
        "stadededeveloppement": [feature.stadededeveloppement],
        "hauteurarbre": [feature.hauteurarbre],
        "typenature": [feature.typenature],
        "latitude": [feature.latitude],
        "longitude": [feature.longitude]
    }

    df = pd.DataFrame(data)

    start_time = time.perf_counter()

    prediction = model.predict(df)[0]

    duration = time.perf_counter() - start_time

    # Classify prediction into a fixed year range
    if prediction < 1925:
        year_range = "1900-1924"
    elif prediction < 1950:
        year_range = "1925-1949"
    elif prediction < 1975:
        year_range = "1950-1974"
    elif prediction < 2000:
        year_range = "1975-1999"
    else:
        year_range = "2000-2024"

    # Update Prometheus metrics
    PREDICTIONS_TOTAL.labels(year_range=year_range).inc()
    PREDICTION_DURATION.observe(duration)

    return PredictionResponse(
        prediction=float(prediction),
        label="Année de plantation estimée : " + str(round(prediction))
    )


# --------------------------------------------------
# 6. PROMETHEUS METRICS ENDPOINT
# --------------------------------------------------

@app.get("/metrics")
def metrics():

    return Response(
        content=generate_latest(),
        media_type=CONTENT_TYPE_LATEST
    )


# --------------------------------------------------
# 7. FEEDBACK ENDPOINT
# --------------------------------------------------

@app.post("/api/helpdata")
def receive_feedback(feedback: Feedback):

    # Create directory if it does not exist
    HELP_DATA_PATH.mkdir(parents=True, exist_ok=True)

    # Convert feedback into a dictionary
    feedback_data = feedback.model_dump()

    # Generate a unique filename
    filename = f"feedback_{uuid.uuid4().hex}.json"

    filepath = HELP_DATA_PATH / filename

    # Save feedback as JSON
    with open(filepath, "w", encoding="utf-8") as file:
        json.dump(feedback_data, file, indent=4, ensure_ascii=False)

    return {
        "status": "success",
        "message": "Feedback saved successfully",
        "filename": filename
    }
