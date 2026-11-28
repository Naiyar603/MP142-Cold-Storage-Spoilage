from pathlib import Path
from datetime import datetime
import csv
import logging

import joblib
import numpy as np
import pandas as pd

from sklearn.metrics import (
    mean_absolute_error,
    mean_squared_error,
    r2_score
)

from sklearn.model_selection import train_test_split
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LinearRegression


# =========================================================
# CONFIGURATION
# =========================================================

ROOT = Path(__file__).resolve().parents[3]

PREDICTION_LOG = ROOT / "predictions" / "prediction_log.csv"
PERFORMANCE_LOG = ROOT / "predictions" / "performance_log.csv"
DRIFT_REPORT = ROOT / "reports" / "drift_report.json"
MODEL_DIR = ROOT / "models"

MODEL_DIR.mkdir(parents=True, exist_ok=True)

logger = logging.getLogger(__name__)


# =========================================================
# 5.1 PREDICTION LOGGING
# =========================================================

def log_prediction(input_data, prediction):

    PREDICTION_LOG.parent.mkdir(parents=True, exist_ok=True)

    row = input_data.copy()
    row["timestamp"] = datetime.now().isoformat()
    row["predicted_spoilage_pct"] = float(prediction)

    df = pd.DataFrame([row])

    df.to_csv(
        PREDICTION_LOG,
        mode="a",
        header=not PREDICTION_LOG.exists(),
        index=False
    )

    logger.info("Prediction logged successfully")


def get_prediction_logs():

    if not PREDICTION_LOG.exists():
        return pd.DataFrame()

    return pd.read_csv(PREDICTION_LOG)


# =========================================================
# 5.2 DATA DRIFT DETECTION
# =========================================================

def detect_data_drift(
    baseline_df,
    recent_df,
    numeric_threshold=2.0,
    categorical_threshold=0.20
):

    results = {}
    drift_detected = False

    numeric_features = baseline_df.select_dtypes(
        include=np.number
    ).columns.intersection(
        recent_df.select_dtypes(include=np.number).columns
    )

    categorical_features = baseline_df.select_dtypes(
        exclude=np.number
    ).columns.intersection(
        recent_df.select_dtypes(exclude=np.number).columns
    )

    # Numeric drift
    for feature in numeric_features:

        baseline_mean = baseline_df[feature].mean()
        recent_mean = recent_df[feature].mean()
        baseline_std = baseline_df[feature].std()

        if pd.isna(baseline_std) or baseline_std == 0:
            shift = 0.0
        else:
            shift = abs(
                recent_mean - baseline_mean
            ) / baseline_std

        detected = shift > numeric_threshold

        if detected:
            drift_detected = True

        results[feature] = {
            "type": "numeric",
            "baseline_mean": float(baseline_mean),
            "recent_mean": float(recent_mean),
            "standardized_shift": float(shift),
            "drift_detected": bool(detected)
        }

    # Categorical drift
    for feature in categorical_features:

        baseline_dist = baseline_df[feature].value_counts(
            normalize=True
        )

        recent_dist = recent_df[feature].value_counts(
            normalize=True
        )

        categories = set(baseline_dist.index) | set(
            recent_dist.index
        )

        difference = sum(
            abs(
                baseline_dist.get(category, 0)
                - recent_dist.get(category, 0)
            )
            for category in categories
        ) / 2

        detected = difference > categorical_threshold

        if detected:
            drift_detected = True

        results[feature] = {
            "type": "categorical",
            "distribution_change": float(difference),
            "drift_detected": bool(detected)
        }

    report = {
        "timestamp": datetime.now().isoformat(),
        "status": (
            "DRIFT DETECTED"
            if drift_detected
            else "NO SIGNIFICANT DRIFT"
        ),
        "features": results
    }

    # Save report
    DRIFT_REPORT.parent.mkdir(parents=True, exist_ok=True)

    import json

    with open(DRIFT_REPORT, "w") as file:
        json.dump(report, file, indent=4)

    logger.info("Drift detection completed")

    return report


def detect_logged_data_drift(min_records=20):

    df = get_prediction_logs()

    if len(df) < min_records:

        return {
            "status": "INSUFFICIENT_DATA",
            "records": len(df),
            "required_records": min_records
        }

    # Remove metadata columns
    excluded_columns = [
        "timestamp",
        "predicted_spoilage_pct"
    ]

    features_df = df.drop(
        columns=excluded_columns,
        errors="ignore"
    )

    split_index = len(features_df) // 2

    baseline = features_df.iloc[:split_index]
    recent = features_df.iloc[split_index:]

    return detect_data_drift(
        baseline,
        recent
    )


# =========================================================
# 5.3 MODEL PERFORMANCE MONITORING
# =========================================================

def calculate_performance(actual, predicted):

    actual = np.asarray(actual, dtype=float)
    predicted = np.asarray(predicted, dtype=float)

    mae = mean_absolute_error(actual, predicted)

    rmse = float(
        np.sqrt(mean_squared_error(actual, predicted))
    )

    r2 = r2_score(actual, predicted)

    non_zero_mask = actual != 0

    if non_zero_mask.any():

        mape = np.mean(
            np.abs(
                (actual[non_zero_mask] - predicted[non_zero_mask])
                / actual[non_zero_mask]
            )
        ) * 100

    else:
        mape = None

    result = {
        "timestamp": datetime.now().isoformat(),
        "MAE": float(mae),
        "RMSE": float(rmse),
        "R2": float(r2),
        "MAPE": (
            float(mape)
            if mape is not None
            else None
        )
    }

    return result


def log_performance(actual, predicted):

    result = calculate_performance(
        actual,
        predicted
    )

    PERFORMANCE_LOG.parent.mkdir(
        parents=True,
        exist_ok=True
    )

    pd.DataFrame([result]).to_csv(
        PERFORMANCE_LOG,
        mode="a",
        header=not PERFORMANCE_LOG.exists(),
        index=False
    )

    logger.info("Performance metrics logged")

    return result


# =========================================================
# 5.4 MLFLOW TRACKING
# =========================================================

def track_with_mlflow(
    metrics,
    parameters=None,
    model_name="MP142"
):

    try:

        import mlflow

        mlflow.set_experiment(
            "MP142 Cold Storage Spoilage"
        )

        with mlflow.start_run():

            mlflow.set_tag(
                "project",
                model_name
            )

            if parameters:

                mlflow.log_params(parameters)

            mlflow.log_metrics({
                key: value
                for key, value in metrics.items()
                if isinstance(value, (int, float))
                and value is not None
            })

            logger.info("MLflow tracking completed")

            return {
                "status": "success",
                "run_id": mlflow.active_run().info.run_id
            }

    except Exception as e:

        logger.exception("MLflow tracking failed")

        return {
            "status": "failed",
            "error": str(e)
        }


# =========================================================
# 5.5 MONITORING DASHBOARD DATA
# =========================================================

def get_dashboard_summary():

    prediction_df = get_prediction_logs()

    summary = {
        "generated_at": datetime.now().isoformat(),
        "total_predictions": len(prediction_df),
        "prediction_logging": (
            "ACTIVE"
            if PREDICTION_LOG.exists()
            else "NOT AVAILABLE"
        )
    }

    if not prediction_df.empty:

        prediction_column = "predicted_spoilage_pct"

        summary["average_predicted_spoilage"] = float(
            prediction_df[prediction_column].mean()
        )

        summary["minimum_prediction"] = float(
            prediction_df[prediction_column].min()
        )

        summary["maximum_prediction"] = float(
            prediction_df[prediction_column].max()
        )

        summary["recent_predictions"] = (
            prediction_df.tail(10).to_dict(orient="records")
        )

    if PERFORMANCE_LOG.exists():

        performance_df = pd.read_csv(
            PERFORMANCE_LOG
        )

        if not performance_df.empty:

            summary["latest_performance"] = (
                performance_df.iloc[-1].to_dict()
            )

    if DRIFT_REPORT.exists():

        import json

        with open(DRIFT_REPORT) as file:
            summary["drift_status"] = json.load(file)

    return summary


# =========================================================
# 5.6 MODEL RETRAINING PIPELINE
# =========================================================

def retrain_candidate_model(
    dataset,
    target_column,
    candidate_path=None
):

    if target_column not in dataset.columns:

        raise ValueError(
            f"Target column '{target_column}' not found"
        )

    data = dataset.dropna(
        subset=[target_column]
    ).copy()

    X = data.drop(columns=[target_column])
    y = data[target_column]

    # Identify column types
    numeric_features = X.select_dtypes(
        include=np.number
    ).columns.tolist()

    categorical_features = X.select_dtypes(
        exclude=np.number
    ).columns.tolist()

    # Numeric preprocessing
    numeric_pipeline = Pipeline([
        ("imputer", SimpleImputer(strategy="median"))
    ])

    # Categorical preprocessing
    categorical_pipeline = Pipeline([
        ("imputer", SimpleImputer(strategy="most_frequent")),
        ("encoder", OneHotEncoder(
            handle_unknown="ignore"
        ))
    ])

    # Combined preprocessing
    preprocessing = ColumnTransformer([
        ("numeric", numeric_pipeline, numeric_features),
        ("categorical", categorical_pipeline, categorical_features)
    ])

    candidate_model = Pipeline([
        ("preprocessing", preprocessing),
        ("model", LinearRegression())
    ])

    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=0.20,
        random_state=42
    )

    candidate_model.fit(
        X_train,
        y_train
    )

    predictions = candidate_model.predict(X_test)

    metrics = calculate_performance(
        y_test,
        predictions
    )

    # Candidate model is saved separately
    if candidate_path is None:

        candidate_path = (
            MODEL_DIR / "candidate_model.joblib"
        )

    candidate_path = Path(candidate_path)

    candidate_path.parent.mkdir(
        parents=True,
        exist_ok=True
    )

    joblib.dump(
        candidate_model,
        candidate_path
    )

    logger.info(
        "Candidate model trained and saved"
    )

    return {
        "status": "success",
        "candidate_model_path": str(candidate_path),
        "metrics": metrics,
        "training_records": len(X_train),
        "testing_records": len(X_test)
    }