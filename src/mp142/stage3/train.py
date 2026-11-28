
"""
MP142 - Cold Storage Spoilage Prediction
Stage 3: Model Training, Evaluation, Hyperparameter Tuning & MLflow

Run:
    python -m src.mp142.stage3.train
"""

from pathlib import Path
import json
import warnings

import joblib
import yaml
import numpy as np
import pandas as pd

import mlflow
import mlflow.sklearn

from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.impute import SimpleImputer

from sklearn.dummy import DummyRegressor
from sklearn.linear_model import LinearRegression
from sklearn.ensemble import RandomForestRegressor, GradientBoostingRegressor
from sklearn.svm import SVR

from sklearn.model_selection import GridSearchCV
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

warnings.filterwarnings("ignore")


# ============================================================
# 1. PROJECT PATHS & CONFIGURATION
# ============================================================

ROOT = Path(__file__).resolve().parents[3]

PARAMS_PATH = ROOT / "params.yaml"

TRAIN_PATH = ROOT / "data" / "processed" / "train_clean.csv"
VALIDATION_PATH = ROOT / "data" / "processed" / "later_clean.csv"
HOLDOUT_PATH = ROOT / "data" / "processed" / "holdout_clean.csv"

MODEL_DIR = ROOT / "models"
REPORT_DIR = ROOT / "reports" / "stage3"
PREDICTION_DIR = ROOT / "predictions"

MODEL_PATH = MODEL_DIR / "champion_model.joblib"

MODEL_DIR.mkdir(parents=True, exist_ok=True)
REPORT_DIR.mkdir(parents=True, exist_ok=True)
PREDICTION_DIR.mkdir(parents=True, exist_ok=True)


# ============================================================
# 2. LOAD CONFIGURATION
# ============================================================

with open(PARAMS_PATH, "r", encoding="utf-8") as file:
    CONFIG = yaml.safe_load(file)

RANDOM_STATE = CONFIG["random_state"]

TARGET = CONFIG["target"]["name"]

NUMERICAL_FEATURES = CONFIG["features"]["numerical"]
CATEGORICAL_FEATURES = CONFIG["features"]["categorical"]

ALL_FEATURES = NUMERICAL_FEATURES + CATEGORICAL_FEATURES

CV_FOLDS = CONFIG["training"]["cv_folds"]


# ============================================================
# 3. LOAD DATA
# ============================================================

print("=" * 70)
print("MP142 - STAGE 3 MODEL TRAINING")
print("=" * 70)

train_df = pd.read_csv(TRAIN_PATH)
validation_df = pd.read_csv(VALIDATION_PATH)
holdout_df = pd.read_csv(HOLDOUT_PATH)

print("\nDatasets loaded successfully.")

print(f"Training rows   : {len(train_df)}")
print(f"Validation rows : {len(validation_df)}")
print(f"Holdout rows   : {len(holdout_df)}")


# ============================================================
# 4. DATA PREPARATION
# ============================================================

def prepare_features(df):
    """
    Select only the approved feature columns.
    Leakage-prone and identifier columns are excluded.
    """

    missing_features = [
        feature for feature in ALL_FEATURES
        if feature not in df.columns
    ]

    if missing_features:
        raise ValueError(
            f"Missing features in dataset: {missing_features}"
        )

    X = df[ALL_FEATURES].copy()

    for col in NUMERICAL_FEATURES:
        X[col] = pd.to_numeric(X[col], errors="coerce")

    for col in CATEGORICAL_FEATURES:
        X[col] = X[col].astype("object")

    return X


X_train = prepare_features(train_df)
y_train = train_df[TARGET]

X_validation = prepare_features(validation_df)
y_validation = validation_df[TARGET]

X_holdout = prepare_features(holdout_df)


# ============================================================
# 5. PREPROCESSING PIPELINE
# ============================================================

numerical_pipeline = Pipeline(
    steps=[
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler()),
    ]
)

categorical_pipeline = Pipeline(
    steps=[
        ("imputer", SimpleImputer(strategy="most_frequent")),
        ("encoder", OneHotEncoder(handle_unknown="ignore")),
    ]
)

preprocessor = ColumnTransformer(
    transformers=[
        ("numerical", numerical_pipeline, NUMERICAL_FEATURES),
        ("categorical", categorical_pipeline, CATEGORICAL_FEATURES),
    ],
    remainder="drop"
)


# ============================================================
# 6. MODEL DEFINITIONS
# ============================================================

models = {
    "Dummy_Baseline": DummyRegressor(strategy="mean"),

    "Linear_Regression": LinearRegression(),

    "Random_Forest": RandomForestRegressor(
        n_estimators=200,
        random_state=RANDOM_STATE,
        n_jobs=-1
    ),

    "Gradient_Boosting": GradientBoostingRegressor(
        random_state=RANDOM_STATE
    ),

    "SVR": SVR(),

}


# XGBoost
try:
    from xgboost import XGBRegressor

    models["XGBoost"] = XGBRegressor(
        n_estimators=200,
        max_depth=5,
        learning_rate=0.05,
        subsample=0.8,
        colsample_bytree=0.8,
        random_state=RANDOM_STATE,
        objective="reg:squarederror",
        n_jobs=-1
    )

except ImportError:
    print("XGBoost not available. Skipping.")


# LightGBM
try:
    from lightgbm import LGBMRegressor

    models["LightGBM"] = LGBMRegressor(
        n_estimators=200,
        learning_rate=0.05,
        max_depth=-1,
        random_state=RANDOM_STATE,
        verbosity=-1,
        n_jobs=-1
    )

except ImportError:
    print("LightGBM not available. Skipping.")


# ============================================================
# 7. METRIC CALCULATION
# ============================================================

def calculate_metrics(y_true, y_pred):

    y_true = np.asarray(y_true)
    y_pred = np.asarray(y_pred)

    mae = mean_absolute_error(y_true, y_pred)

    rmse = np.sqrt(mean_squared_error(y_true, y_pred))

    r2 = r2_score(y_true, y_pred)

    # MAPE is calculated only where actual values are non-zero.
    non_zero_mask = y_true != 0

    if np.any(non_zero_mask):
        mape = np.mean(
            np.abs(
                (y_true[non_zero_mask] - y_pred[non_zero_mask])
                / y_true[non_zero_mask]
            )
        ) * 100
    else:
        mape = np.nan

    return {
        "MAE": float(mae),
        "RMSE": float(rmse),
        "R2": float(r2),
        "MAPE": float(mape),
    }


# ============================================================
# 8. MODEL PIPELINE
# ============================================================

def create_pipeline(model):

    return Pipeline(
        steps=[
            ("preprocessor", preprocessor),
            ("model", model)
        ]
    )


# ============================================================
# 9. HYPERPARAMETER TUNING
# ============================================================

param_grids = {

    "Random_Forest": {
        "model__n_estimators": [100, 200],
        "model__max_depth": [None, 10, 20],
        "model__min_samples_split": [2, 5],
        "model__min_samples_leaf": [1, 2],
    },

    "Gradient_Boosting": {
        "model__n_estimators": [100, 200],
        "model__learning_rate": [0.05, 0.1],
        "model__max_depth": [2, 3],
    },

    "SVR": {
        "model__C": [1, 10, 100],
        "model__epsilon": [0.1, 0.2],
        "model__kernel": ["rbf"],
    },

}


# ============================================================
# 10. MLFLOW CONFIGURATION
# ============================================================

mlflow.set_tracking_uri(
    f"sqlite:///{ROOT / 'mlflow.db'}"
)

mlflow.set_experiment("MP142_Stage3_Model_Training")


# ============================================================
# 11. MODEL TRAINING & EVALUATION
# ============================================================

results = []

trained_models = {}

print("\nStarting model training...\n")


for model_name, model in models.items():

    print("-" * 70)
    print(f"Training: {model_name}")

    pipeline = create_pipeline(model)

    with mlflow.start_run(run_name=model_name):

        mlflow.set_tag("stage", "stage3")
        mlflow.set_tag("model_name", model_name)
        mlflow.set_tag("dataset", "MP142")

        mlflow.log_param("model_name", model_name)
        mlflow.log_param("cv_folds", CV_FOLDS)
        mlflow.log_param("random_state", RANDOM_STATE)

        mlflow.log_param(
            "features",
            ",".join(ALL_FEATURES)
        )

        # ----------------------------------------------------
        # Hyperparameter tuning
        # ----------------------------------------------------

        if model_name in param_grids:

            print(f"Performing {CV_FOLDS}-fold GridSearchCV...")

            grid_search = GridSearchCV(
                estimator=pipeline,
                param_grid=param_grids[model_name],
                scoring="neg_mean_absolute_error",
                cv=CV_FOLDS,
                n_jobs=-1,
                verbose=0
            )

            grid_search.fit(X_train, y_train)

            best_pipeline = grid_search.best_estimator_

            best_params = grid_search.best_params_

            best_cv_mae = -grid_search.best_score_

            mlflow.log_params(best_params)

            mlflow.log_metric(
                "CV_MAE",
                float(best_cv_mae)
            )

            print(f"Best CV MAE: {best_cv_mae:.4f}")

        else:

            pipeline.fit(X_train, y_train)

            best_pipeline = pipeline

            best_params = model.get_params()

        # ----------------------------------------------------
        # Validation evaluation
        # ----------------------------------------------------

        validation_predictions = best_pipeline.predict(
            X_validation
        )

        metrics = calculate_metrics(
            y_validation,
            validation_predictions
        )

        mlflow.log_metrics(metrics)

        print("Validation Metrics:")

        for metric_name, metric_value in metrics.items():
            print(f"{metric_name}: {metric_value:.4f}")

        # ----------------------------------------------------
        # Log model to MLflow
        # ----------------------------------------------------

        mlflow.sklearn.log_model(
            sk_model=best_pipeline,
            name="model",
            serialization_format="pickle"
        )

        run_id = mlflow.active_run().info.run_id

        results.append({
            "model": model_name,
            "run_id": run_id,
            **metrics
        })

        trained_models[model_name] = {
            "pipeline": best_pipeline,
            "metrics": metrics,
            "run_id": run_id,
            "params": best_params
        }


# ============================================================
# 12. MODEL COMPARISON
# ============================================================

results_df = pd.DataFrame(results)

results_df = results_df.sort_values(
    by="MAE",
    ascending=True
).reset_index(drop=True)

comparison_path = REPORT_DIR / "model_comparison.csv"

results_df.to_csv(
    comparison_path,
    index=False
)

print("\n" + "=" * 70)
print("MODEL COMPARISON")
print("=" * 70)

print(results_df.to_string(index=False))


# ============================================================
# 13. SELECT CHAMPION MODEL
# ============================================================

champion_name = results_df.iloc[0]["model"]

champion_info = trained_models[champion_name]

champion_model = champion_info["pipeline"]

champion_metrics = champion_info["metrics"]

champion_run_id = champion_info["run_id"]

print("\n" + "=" * 70)
print("CHAMPION MODEL")
print("=" * 70)

print(f"Model: {champion_name}")
print(f"Run ID: {champion_run_id}")

print("\nMetrics:")

for metric, value in champion_metrics.items():
    print(f"{metric}: {value:.4f}")


# ============================================================
# 14. SAVE CHAMPION MODEL
# ============================================================

joblib.dump(
    champion_model,
    MODEL_PATH
)

print(f"\nChampion model saved to: {MODEL_PATH}")


# ============================================================
# 15. SAVE CHAMPION REPORT
# ============================================================

champion_report = {
    "stage": "stage3",
    "champion_model": champion_name,
    "run_id": champion_run_id,
    "validation_metrics": champion_metrics,
    "features": ALL_FEATURES,
    "target": TARGET,
    "training_rows": int(len(train_df)),
    "validation_rows": int(len(validation_df)),
}

report_path = REPORT_DIR / "best_model_report.json"

with open(report_path, "w", encoding="utf-8") as file:

    json.dump(
        champion_report,
        file,
        indent=4
    )


# ============================================================
# 16. FINAL HOLDOUT PREDICTIONS
# ============================================================

print("\nGenerating holdout predictions...")

holdout_predictions = champion_model.predict(X_holdout)

predictions_df = pd.DataFrame({
    "record_id": holdout_df["record_id"],
    "prediction": holdout_predictions
})

predictions_path = (
    PREDICTION_DIR / "holdout_predictions.csv"
)

predictions_df.to_csv(
    predictions_path,
    index=False
)

print(f"Holdout predictions saved: {predictions_path}")


# ============================================================
# 17. FINAL SUMMARY
# ============================================================

print("\n" + "=" * 70)
print("STAGE 3 COMPLETED")
print("=" * 70)

print(f"Models trained       : {len(results_df)}")
print(f"Champion model       : {champion_name}")
print(f"Champion MAE        : {champion_metrics['MAE']:.4f}")
print(f"Champion RMSE       : {champion_metrics['RMSE']:.4f}")
print(f"Champion R2         : {champion_metrics['R2']:.4f}")
print(f"Champion MAPE       : {champion_metrics['MAPE']:.4f}%")

print("\nGenerated Files:")

print(f"1. Champion model: {MODEL_PATH}")
print(f"2. Model comparison: {comparison_path}")
print(f"3. Champion report: {report_path}")
print(f"4. Holdout predictions: {predictions_path}")
print(f"5. MLflow database: {ROOT / 'mlflow.db'}")

print("\nStage 3 training pipeline finished.")
