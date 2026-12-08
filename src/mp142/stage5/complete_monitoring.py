
from pathlib import Path
import yaml
import numpy as np
import pandas as pd
import mlflow
import mlflow.sklearn

from mlflow.tracking import MlflowClient
from sklearn.metrics import mean_absolute_error

ROOT = Path(__file__).resolve().parents[3]

TRAIN_PATH = ROOT / "data/processed/train_clean.csv"
LATER_PATH = ROOT / "data/processed/later_clean.csv"
FINDINGS_PATH = ROOT / "reports/findings.yaml"

MODEL_NAME = "MP142_Cold_Storage_Spoilage"
EXPERIMENT_NAME = "MP142_Cold_Storage_Spoilage"

NUMERIC = [
    "storage_days",
    "temp_set_c",
    "humidity_pct",
    "power_cuts_hours",
    "bag_weight_kg",
    "door_openings_per_day",
]

CATEGORICAL = ["crop", "chamber"]
FEATURES = NUMERIC + CATEGORICAL
TARGET = "spoilage_pct"

# --------------------------------------------------
# Load datasets and registered models
# --------------------------------------------------

train = pd.read_csv(TRAIN_PATH)
later = pd.read_csv(LATER_PATH)

later["date"] = pd.to_datetime(later["date"], errors="coerce")
later = later.sort_values("date").reset_index(drop=True)

mlflow.set_tracking_uri(f"sqlite:///{ROOT / 'mlflow.db'}")
client = MlflowClient()

v1 = mlflow.sklearn.load_model(f"models:/{MODEL_NAME}/1")
v2 = mlflow.sklearn.load_model(f"models:/{MODEL_NAME}/2")

# --------------------------------------------------
# Population Stability Index, using 10 bins
# --------------------------------------------------

def calculate_psi(reference, comparison, bins=10):
    reference = pd.to_numeric(reference, errors="coerce").dropna().to_numpy()
    comparison = pd.to_numeric(comparison, errors="coerce").dropna().to_numpy()

    if len(reference) == 0 or len(comparison) == 0:
        raise ValueError("PSI cannot be calculated on empty data.")

    # Use reference-data deciles to define the 10 bins.
    internal_edges = np.quantile(
        reference, np.linspace(0, 1, bins + 1)[1:-1]
    )
    internal_edges = np.unique(internal_edges)

    # Include extreme values in the first/last bin.
    edges = np.concatenate(([-np.inf], internal_edges, [np.inf]))

    ref_counts, _ = np.histogram(reference, bins=edges)
    comp_counts, _ = np.histogram(comparison, bins=edges)

    ref_pct = ref_counts / len(reference)
    comp_pct = comp_counts / len(comparison)

    epsilon = 1e-6
    ref_pct = np.clip(ref_pct, epsilon, None)
    comp_pct = np.clip(comp_pct, epsilon, None)

    return float(np.sum(
        (comp_pct - ref_pct) * np.log(comp_pct / ref_pct)
    ))


psi_values = {}

for column in NUMERIC:
    psi_values[column] = calculate_psi(
        train[column],
        later[column],
        bins=10
    )

most_drifted_feature = max(psi_values, key=psi_values.get)

# --------------------------------------------------
# V1 MAE by chamber on all later data
# --------------------------------------------------

X_later = later[FEATURES]
y_later = later[TARGET].astype(float)

v1_predictions = v1.predict(X_later)

later_eval = later[["chamber"]].copy()
later_eval["actual"] = y_later.to_numpy()
later_eval["prediction"] = v1_predictions
later_eval["absolute_error"] = np.abs(
    later_eval["actual"] - later_eval["prediction"]
)

mae_by_group = (
    later_eval.groupby("chamber")["absolute_error"]
    .mean()
    .to_dict()
)

worst_served_group = max(mae_by_group, key=mae_by_group.get)

# --------------------------------------------------
# V1 and V2 MAE on the same final 30% of later data
# --------------------------------------------------

split_index = int(len(later) * 0.70)
check = later.iloc[split_index:].copy()

X_check = check[FEATURES]
y_check = check[TARGET].astype(float)

v1_check_predictions = v1.predict(X_check)
v2_check_predictions = v2.predict(X_check)

mae_v1 = float(mean_absolute_error(y_check, v1_check_predictions))
mae_v2 = float(mean_absolute_error(y_check, v2_check_predictions))

improvement = (mae_v1 - mae_v2) / mae_v1 if mae_v1 else 0.0
decision = "promote" if improvement >= 0.12 else "keep"

# --------------------------------------------------
# Retrieve MLflow tracking information
# --------------------------------------------------

v1_info = client.get_model_version(MODEL_NAME, "1")
champion_version = client.get_model_version_by_alias(
    MODEL_NAME, "champion"
)

experiment = mlflow.get_experiment_by_name(EXPERIMENT_NAME)

if experiment is None:
    raise RuntimeError("Expected MLflow experiment was not found.")

# --------------------------------------------------
# Update findings.yaml, preserving every existing key
# --------------------------------------------------

with open(FINDINGS_PATH, "r", encoding="utf-8") as f:
    findings = yaml.safe_load(f)

findings["tracking"]["experiment_name"] = EXPERIMENT_NAME
findings["tracking"]["best_run_id"] = v1_info.run_id
findings["tracking"]["registered_model_name"] = MODEL_NAME
findings["tracking"]["champion_version"] = int(champion_version.version)

findings["monitoring"]["psi"] = psi_values
findings["monitoring"]["most_drifted_feature"] = most_drifted_feature

findings["monitoring"]["mae_by_group"] = {
    "Chamber 1": float(mae_by_group["Chamber 1"]),
    "Chamber 2": float(mae_by_group["Chamber 2"]),
    "Chamber 3": float(mae_by_group["Chamber 3"]),
}

findings["monitoring"]["worst_served_group"] = worst_served_group
findings["monitoring"]["mae_v1_on_check"] = mae_v1
findings["monitoring"]["mae_v2_on_check"] = mae_v2
findings["monitoring"]["decision"] = decision

with open(FINDINGS_PATH, "w", encoding="utf-8") as f:
    yaml.safe_dump(
        findings,
        f,
        sort_keys=False,
        allow_unicode=True
    )

# --------------------------------------------------
# Display results
# --------------------------------------------------

print("\n========== PSI RESULTS (10 BINS) ==========")
for feature, value in psi_values.items():
    print(f"{feature}: {value:.6f}")

print("\nMost drifted feature:", most_drifted_feature)

print("\n========== V1 MAE BY CHAMBER ==========")
for group, value in mae_by_group.items():
    print(f"{group}: {value:.6f}")

print("Worst served group:", worst_served_group)

print("\n========== V1 vs V2 CHECK ==========")
print(f"V1 MAE: {mae_v1:.6f}")
print(f"V2 MAE: {mae_v2:.6f}")
print(f"Improvement: {improvement * 100:.2f}%")
print(f"Decision: {decision}")
print(f"Champion version: {champion_version.version}")

print("\nUpdated:", FINDINGS_PATH)
