
from pathlib import Path
import hashlib
import json
import time
import warnings

import joblib
import mlflow
import mlflow.sklearn
import numpy as np
import pandas as pd
import yaml

from mlflow.tracking import MlflowClient
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.impute import SimpleImputer
from sklearn.ensemble import RandomForestRegressor, GradientBoostingRegressor
from sklearn.linear_model import LinearRegression
from sklearn.dummy import DummyRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import cross_val_score

warnings.filterwarnings("ignore")

# ============================================================
# 1. PATHS AND CONFIGURATION
# ============================================================

ROOT = Path(__file__).resolve().parents[3]

TRAIN_PATH = ROOT / "data/processed/train_clean.csv"
LATER_PATH = ROOT / "data/processed/later_clean.csv"
HOLDOUT_PATH = ROOT / "data/processed/holdout_clean.csv"
ORIGINAL_TRAIN_PATH = ROOT / "original_data/G260_MP142/data/train.csv"
PARAMS_PATH = ROOT / "params.yaml"

MODEL_DIR = ROOT / "models"
REPORT_DIR = ROOT / "reports/stage3"
PREDICTION_DIR = ROOT / "predictions"

for folder in [MODEL_DIR, REPORT_DIR, PREDICTION_DIR]:
    folder.mkdir(parents=True, exist_ok=True)

MODEL_PATH = MODEL_DIR / "champion_model.joblib"
MODEL_NAME = "MP142_Cold_Storage_Spoilage"

with open(PARAMS_PATH, "r", encoding="utf-8") as f:
    CONFIG = yaml.safe_load(f)

TARGET = CONFIG["target"]["name"]
NUMERIC = CONFIG["features"]["numerical"]
CATEGORICAL = CONFIG["features"]["categorical"]
FEATURES = NUMERIC + CATEGORICAL
RANDOM_STATE = CONFIG["random_state"]
CV_FOLDS = CONFIG["training"]["cv_folds"]

# Hash the untouched original training CSV.
data_sha256 = hashlib.sha256(
    ORIGINAL_TRAIN_PATH.read_bytes()
).hexdigest()

print("Original training SHA256:", data_sha256)

# ============================================================
# 2. LOAD DATA
# ============================================================

train = pd.read_csv(TRAIN_PATH)
later = pd.read_csv(LATER_PATH)
holdout = pd.read_csv(HOLDOUT_PATH)

for df in [train, later]:
    df["date"] = pd.to_datetime(df["date"], errors="coerce")

later = later.sort_values("date").reset_index(drop=True)

print("Train:", train.shape)
print("Later:", later.shape)
print("Holdout:", holdout.shape)

# Chronological 70/30 split of later dataset.
split_index = int(len(later) * 0.70)

later_train = later.iloc[:split_index].copy()
later_check = later.iloc[split_index:].copy()

print("Later training rows:", len(later_train))
print("Later check rows:", len(later_check))

# ============================================================
# 3. FEATURES AND PIPELINE
# ============================================================

def get_xy(df):
    missing = [c for c in FEATURES if c not in df.columns]
    if missing:
        raise ValueError(f"Missing features: {missing}")

    X = df[FEATURES].copy()

    for col in NUMERIC:
        X[col] = pd.to_numeric(X[col], errors="coerce")

    for col in CATEGORICAL:
        X[col] = X[col].astype("object")

    y = df[TARGET].astype(float) if TARGET in df.columns else None
    return X, y


def make_pipeline(model):
    numeric_pipe = Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler())
    ])

    categorical_pipe = Pipeline([
        ("imputer", SimpleImputer(strategy="most_frequent")),
        ("encoder", OneHotEncoder(handle_unknown="ignore"))
    ])

    preprocessor = ColumnTransformer([
        ("numeric", numeric_pipe, NUMERIC),
        ("categorical", categorical_pipe, CATEGORICAL)
    ])

    return Pipeline([
        ("preprocessor", preprocessor),
        ("model", model)
    ])


def metrics(y_true, predictions):
    return {
        "MAE": float(mean_absolute_error(y_true, predictions)),
        "RMSE": float(np.sqrt(mean_squared_error(y_true, predictions))),
        "R2": float(r2_score(y_true, predictions))
    }


X_train, y_train = get_xy(train)
X_check, y_check = get_xy(later_check)
X_later, y_later = get_xy(later)
X_holdout, _ = get_xy(holdout)

# ============================================================
# 4. SELECT MODEL USING TRAINING DATA ONLY
# ============================================================

candidates = {
    "RandomForest": RandomForestRegressor(
        n_estimators=250,
        min_samples_leaf=2,
        random_state=RANDOM_STATE,
        n_jobs=-1
    ),
    "GradientBoosting": GradientBoostingRegressor(
        n_estimators=150,
        learning_rate=0.05,
        max_depth=2,
        random_state=RANDOM_STATE
    ),
    "LinearRegression": LinearRegression(),
    "DummyBaseline": DummyRegressor(strategy="mean")
}

try:
    from xgboost import XGBRegressor
    candidates["XGBoost"] = XGBRegressor(
        n_estimators=200,
        max_depth=4,
        learning_rate=0.05,
        subsample=0.8,
        colsample_bytree=0.8,
        objective="reg:squarederror",
        random_state=RANDOM_STATE,
        n_jobs=-1
    )
except ImportError:
    print("XGBoost unavailable; skipping.")

cv_results = []

print("\nComparing candidate models using cross-validation...")

for name, estimator in candidates.items():
    pipeline = make_pipeline(estimator)

    scores = cross_val_score(
        pipeline,
        X_train,
        y_train,
        cv=CV_FOLDS,
        scoring="neg_mean_absolute_error",
        n_jobs=-1
    )

    cv_mae = float(-scores.mean())
    cv_results.append((name, cv_mae, estimator))

    print(f"{name}: CV MAE = {cv_mae:.4f}")

cv_results.sort(key=lambda item: item[1])
best_name, best_cv_mae, best_estimator = cv_results[0]

print("\nSelected model:", best_name)

# ============================================================
# 5. MLFLOW CONFIGURATION
# ============================================================

mlflow.set_tracking_uri(f"sqlite:///{ROOT / 'mlflow.db'}")
mlflow.set_experiment("MP142_Cold_Storage_Spoilage")

client = MlflowClient()


def log_and_register(run_name, model, X_fit, y_fit, X_eval, y_eval, version_tag):
    pipeline = make_pipeline(model)
    pipeline.fit(X_fit, y_fit)

    predictions = pipeline.predict(X_eval)
    result = metrics(y_eval, predictions)

    with mlflow.start_run(run_name=run_name) as run:
        mlflow.set_tag("stage", version_tag)
        mlflow.set_tag("model_name", best_name)

        mlflow.log_param("data_sha256", data_sha256)
        mlflow.log_param("model_name", best_name)
        mlflow.log_param("cv_folds", CV_FOLDS)
        mlflow.log_param("random_state", RANDOM_STATE)
        mlflow.log_param("features", ",".join(FEATURES))
        mlflow.log_param("training_rows", len(X_fit))

        mlflow.log_metric("MAE", result["MAE"])
        mlflow.log_metric("RMSE", result["RMSE"])
        mlflow.log_metric("R2", result["R2"])

        mlflow.sklearn.log_model(
    sk_model=pipeline,
    name="model",
    registered_model_name=MODEL_NAME,
    skops_trusted_types=["numpy.dtype"]
)

        run_id = run.info.run_id

    # Wait for the registered model version to become READY.
    versions = client.search_model_versions(
        f"name='{MODEL_NAME}'"
    )
    matching = [
        v for v in versions
        if v.run_id == run_id
    ]

    if not matching:
        raise RuntimeError(
            f"Model version not found for MLflow run {run_id}"
        )

    version = matching[0].version

    for _ in range(30):
        current = client.get_model_version(MODEL_NAME, version)
        if current.status == "READY":
            break
        time.sleep(2)
    else:
        raise RuntimeError("MLflow model registration did not become READY")

    return pipeline, result, run_id, version


# ============================================================
# 6. V1: TRAIN ON CLEANED ORIGINAL TRAIN DATA
# ============================================================

print("\nTraining V1...")

v1_model, v1_check_metrics, v1_run_id, v1_version = log_and_register(
    "MP142_V1",
    best_estimator,
    X_train,
    y_train,
    X_check,
    y_check,
    "v1"
)

print("V1 registered version:", v1_version)
print("V1 check metrics:", v1_check_metrics)

# Per-chamber V1 MAE on the complete later dataset.
v1_later_predictions = v1_model.predict(X_later)

later_results = later[["chamber"]].copy()
later_results["actual"] = y_later.to_numpy()
later_results["prediction"] = v1_later_predictions
later_results["absolute_error"] = np.abs(
    later_results["actual"] - later_results["prediction"]
)

mae_by_chamber = (
    later_results.groupby("chamber")["absolute_error"]
    .mean()
    .to_dict()
)

# ============================================================
# 7. V2: TRAIN ON ORIGINAL + FIRST 70% OF LATER
# ============================================================

print("\nTraining V2...")

v2_training = pd.concat(
    [train, later_train],
    ignore_index=True
)

X_v2, y_v2 = get_xy(v2_training)

v2_model, v2_check_metrics, v2_run_id, v2_version = log_and_register(
    "MP142_V2",
    best_estimator,
    X_v2,
    y_v2,
    X_check,
    y_check,
    "v2"
)

print("V2 registered version:", v2_version)
print("V2 check metrics:", v2_check_metrics)

# ============================================================
# 8. PROMOTION DECISION: AT LEAST 12% MAE IMPROVEMENT
# ============================================================

v1_mae = v1_check_metrics["MAE"]
v2_mae = v2_check_metrics["MAE"]

improvement = (v1_mae - v2_mae) / v1_mae if v1_mae else 0.0

if improvement >= 0.12:
    champion_model = v2_model
    champion_version = v2_version
    decision = "PROMOTE_V2"
else:
    champion_model = v1_model
    champion_version = v1_version
    decision = "RETAIN_V1"

client.set_registered_model_alias(
    MODEL_NAME,
    "champion",
    champion_version
)

print("\nPromotion decision:", decision)
print(f"MAE improvement: {improvement * 100:.2f}%")
print("Champion version:", champion_version)

# ============================================================
# 9. FINAL HOLDOUT PREDICTIONS
# ============================================================

holdout_predictions = champion_model.predict(X_holdout)

prediction_df = pd.DataFrame({
    "record_id": holdout["record_id"],
    "prediction": holdout_predictions
})

prediction_df.to_csv(
    PREDICTION_DIR / "holdout_predictions.csv",
    index=False
)

print("\nHoldout predictions saved.")

# ============================================================
# 10. REPORTS
# ============================================================

report = {
    "experiment_name": "MP142_Cold_Storage_Spoilage",
    "registered_model_name": MODEL_NAME,
    "best_model": best_name,
    "v1_run_id": v1_run_id,
    "v2_run_id": v2_run_id,
    "v1_version": str(v1_version),
    "v2_version": str(v2_version),
    "champion_version": str(champion_version),
    "v1_mae_on_check": v1_mae,
    "v2_mae_on_check": v2_mae,
    "mae_improvement_fraction": improvement,
    "decision": decision,
    "mae_by_group": {
        str(k): float(v) for k, v in mae_by_chamber.items()
    },
    "data_sha256": data_sha256
}

with open(REPORT_DIR / "training_report.json", "w", encoding="utf-8") as f:
    json.dump(report, f, indent=4)

joblib.dump(champion_model, MODEL_PATH)

print("\n============================================")
print("STAGE 3 COMPLETED")
print("============================================")
print("Champion:", decision)
print("Champion version:", champion_version)
print("Champion MAE:", champion_model)
print("MLflow database:", ROOT / "mlflow.db")
print("Predictions:", PREDICTION_DIR / "holdout_predictions.csv")
print("Report:", REPORT_DIR / "training_report.json")
