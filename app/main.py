
from pathlib import Path
import logging
import joblib
import pandas as pd

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field
from src.mp142.stage5 import monitoring


# Logging Configuration
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(message)s"
)

logger = logging.getLogger(__name__)


ROOT = Path(__file__).resolve().parent.parent
MODEL_PATH = ROOT / "models" / "champion_model.joblib"

model = joblib.load(MODEL_PATH)
logger.info("Champion model loaded successfully")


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

# stage 5.3 Input

class PerformanceInput(BaseModel):
    actual: list[float]
    predicted: list[float]


class MLflowInput(BaseModel):
    metrics: dict[str, float]
    parameters: dict | None = None
    model_name: str = "MP142"

class RetrainingInput(BaseModel):
    dataset_path: str
    target_column: str


@app.get("/")
def home():
    logger.info("Home endpoint accessed")

    return {
        "project": "MP142 Cold Storage Spoilage Prediction",
        "status": "API is running",
        "docs": "/docs"
    }


@app.get("/health")
def health_check():
    logger.info("Health check requested")

    return {
        "status": "healthy",
        "model_loaded": model is not None
    }


@app.post("/predict")
def predict_spoilage(data: PredictionInput):
    try:
        logger.info("Prediction request received")

        input_data = pd.DataFrame([data.model_dump()])

        prediction = model.predict(input_data)[0]

        monitoring.log_prediction(
            data.model_dump(),
            prediction
        )

        logger.info(
            "Prediction completed successfully: %.2f%%",
            float(prediction)
        )

        return {
            "predicted_spoilage_pct": round(float(prediction), 2),
            "unit": "percentage",
            "model": "Linear Regression"
        }

    except Exception as e:
        logger.exception("Prediction failed")

        raise HTTPException(
            status_code=500,
            detail=f"Prediction failed: {str(e)}"
        )

@app.get("/monitoring/drift")
def check_data_drift():
    try:
        logger.info("Data drift detection requested")

        result = monitoring.detect_logged_data_drift()

        return result

    except Exception as e:
        logger.exception("Data drift detection failed")

        raise HTTPException(
            status_code=500,
            detail=f"Data drift detection failed: {str(e)}"
        )


@app.post("/monitoring/performance")
def monitor_performance(data: PerformanceInput):
    try:
        logger.info("Performance monitoring requested")

        if len(data.actual) != len(data.predicted):
            raise HTTPException(
                status_code=400,
                detail="Actual and predicted values must have equal length"
            )

        if not data.actual:
            raise HTTPException(
                status_code=400,
                detail="Input lists cannot be empty"
            )

        result = monitoring.log_performance(
            data.actual,
            data.predicted
        )

        return result

    except HTTPException:
        raise

    except Exception as e:
        logger.exception("Performance monitoring failed")

        raise HTTPException(
            status_code=500,
            detail=f"Performance monitoring failed: {str(e)}"
        )


@app.post("/monitoring/mlflow")
def monitor_mlflow(data: MLflowInput):
    try:
        logger.info("MLflow tracking requested")

        result = monitoring.track_with_mlflow(
            metrics=data.metrics,
            parameters=data.parameters,
            model_name=data.model_name
        )

        return result

    except Exception as e:
        logger.exception("MLflow tracking failed")

        raise HTTPException(
            status_code=500,
            detail=f"MLflow tracking failed: {str(e)}"
        )

@app.get("/monitoring/dashboard")
def monitoring_dashboard():
    try:
        logger.info("Monitoring dashboard requested")

        result = monitoring.get_dashboard_summary()

        return result

    except Exception as e:
        logger.exception("Dashboard summary failed")

        raise HTTPException(
            status_code=500,
            detail=f"Dashboard summary failed: {str(e)}"
        )


@app.post("/monitoring/retrain")
def retrain_candidate(data: RetrainingInput):
    try:
        logger.info("Candidate model retraining requested")

        dataset_path = ROOT / data.dataset_path

        if not dataset_path.exists():
            raise HTTPException(
                status_code=404,
                detail=f"Dataset not found: {data.dataset_path}"
            )

        dataset = pd.read_csv(dataset_path)

        if data.target_column not in dataset.columns:
            raise HTTPException(
                status_code=400,
                detail=f"Target column '{data.target_column}' not found in dataset"
            )

        result = monitoring.retrain_candidate_model(
            dataset=dataset,
            target_column=data.target_column
        )

        return result

    except HTTPException:
        raise

    except Exception as e:
        logger.exception("Candidate model retraining failed")

        raise HTTPException(
            status_code=500,
            detail=f"Candidate model retraining failed: {str(e)}"
        )