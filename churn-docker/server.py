"""Offline serving for the exported Telco model."""
import json
import os
from pathlib import Path
from xgboost import XGBClassifier
from contextlib import asynccontextmanager
from typing import Literal

import pandas as pd
from fastapi import FastAPI
from pydantic import BaseModel, ConfigDict, Field

EXAMPLE = {
    "gender": "Female", "SeniorCitizen": 0, "Partner": "Yes", "Dependents": "No",
    "tenure": 6, "PhoneService": "Yes", "MultipleLines": "No",
    "InternetService": "Fiber optic", "OnlineSecurity": "No", "OnlineBackup": "Yes",
    "DeviceProtection": "No", "TechSupport": "No", "StreamingTV": "Yes",
    "StreamingMovies": "No", "Contract": "Month-to-month", "PaperlessBilling": "Yes",
    "PaymentMethod": "Electronic check", "MonthlyCharges": 85.75, "TotalCharges": 514.50
}
YesNo = Literal["Yes", "No"]
Addon = Literal["Yes", "No", "No internet service"]


class Customer(BaseModel):
    model_config = ConfigDict(extra="forbid", allow_inf_nan=False,
                              json_schema_extra={"examples": [EXAMPLE]})
    gender: Literal["Female", "Male"]
    SeniorCitizen: Literal[0, 1]
    Partner: YesNo
    Dependents: YesNo
    tenure: int = Field(ge=0)
    PhoneService: YesNo
    MultipleLines: Literal["No", "Yes", "No phone service"]
    InternetService: Literal["DSL", "Fiber optic", "No"]
    OnlineSecurity: Addon
    OnlineBackup: Addon
    DeviceProtection: Addon
    TechSupport: Addon
    StreamingTV: Addon
    StreamingMovies: Addon
    Contract: Literal["Month-to-month", "One year", "Two year"]
    PaperlessBilling: YesNo
    PaymentMethod: Literal["Bank transfer (automatic)", "Credit card (automatic)",
                           "Electronic check", "Mailed check"]
    MonthlyCharges: float = Field(ge=0)
    TotalCharges: float | None = Field(ge=0)


def encode(customer, columns):
    row = customer.model_dump()
    if row["TotalCharges"] is None:
        row["TotalCharges"] = 0.0
    # Keep every observed category for a single row. Reindexing discards
    # training baselines and fills missing indicator columns with zeros.
    encoded = pd.get_dummies(pd.DataFrame([row]), dtype=int)
    return encoded.reindex(columns=columns, fill_value=0)


def load_model():
    folder = Path(__file__).resolve().parent / "model"
    config = json.loads((folder / "config.json").read_text())
    model_id = config["model_id"]
    model = XGBClassifier(n_jobs=1)
    model.load_model(folder / "churn.ubj")
    columns = config["features"]
    if model.get_booster().feature_names != columns:
        raise ValueError("Feature order differs from the logged XGBoost model.")
    threshold = float(os.getenv("CHURN_THRESHOLD", "0.25"))

    if not 0 <= threshold <= 1:
        raise ValueError("Threshold must be between 0 and 1")

    return model, columns, threshold, model_id


@asynccontextmanager
async def lifespan(app):
    app.state.bundle = load_model()
    yield


app = FastAPI(title="Customer Churn Prediction", lifespan=lifespan)


@app.get("/health")
def health():
    return {"status": "ready", "model_id": app.state.bundle[3]}


class Prediction(BaseModel):
    churn_probability: float = Field(ge=0, le=1)
    churn_prediction: bool
    threshold: float


@app.post("/predict", response_model=Prediction)
def predict(customer: Customer):
    model, columns, threshold, _ = app.state.bundle
    probability = float(model.predict_proba(encode(customer, columns))[0, 1])
    return Prediction(churn_probability=probability,
                      churn_prediction=probability >= threshold, threshold=threshold)
