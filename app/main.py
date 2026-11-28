
from pathlib import Path
import sys
import joblib
import pandas as pd

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field


ROOT = Path(__file__).resolve().parent.parent
MODEL_PATH = ROOT / "models" / "champion_model.joblib"

model = joblib.load(MODEL_PATH)

app = FastAPI(
    title="MP142 Cold Storage Spoilage API",
    description="API for predicting cold storage spoilage percentage.",
    version="1.0.0"
)


class PredictionInput(BaseModel):
    storage_days: float = Field(gt=0)
    temp_set_c: float = Field(ge=0)
    humidity_pct: float = Field(ge=0, le=100)
    power_cuts_hours: float = Field(ge=0, le=150)
    bag_weight_kg: float = Field(gt=0)
    door_openings_per_day: int = Field(ge=0)
    crop: str
    chamber: str
    month: int = Field(ge=1, le=12)
    day_of_week: int = Field(ge=0, le=6)
    day_of_year: int = Field(ge=1, le=366)


@app.get("/")
def home():
    return {
        "project": "MP142 Cold Storage Spoilage Prediction",
        "status": "API is running",
        "docs": "/docs"
    }


@app.get("/health")
def health_check():
    return {
        "status": "healthy",
        "model_loaded": model is not None
    }


@app.post("/predict")
def predict_spoilage(data: PredictionInput):
    try:
        input_data = pd.DataFrame([data.model_dump()])

        prediction = model.predict(input_data)[0]

        return {
            "predicted_spoilage_pct": round(float(prediction), 2),
            "unit": "percentage",
            "model": "Linear Regression"
        }

    except Exception as e:
        raise HTTPException(
            status_code=500,
            detail=f"Prediction failed: {str(e)}"
        )
