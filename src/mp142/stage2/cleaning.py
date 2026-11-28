

"""
MP142 - Stage 2
Data Cleaning, Anomaly Investigation, and Feature Engineering

Run:
    python -m src.mp142.stage2.cleaning

Output:
    data/processed/
    reports/stage2/
"""

from pathlib import Path
import json
import pandas as pd
import numpy as np


# ============================================================
# 1. PROJECT PATHS & CONFIGURATION
# ============================================================

ROOT = Path(__file__).resolve().parents[3]

RAW_DIR = ROOT / "data" / "raw"
PROCESSED_DIR = ROOT / "data" / "processed"
REPORT_DIR = ROOT / "reports" / "stage2"

TRAIN_FILE = RAW_DIR / "train.csv"
LATER_FILE = RAW_DIR / "later.csv"
HOLDOUT_FILE = RAW_DIR / "holdout_features.csv"

TARGET = "spoilage_pct"

PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
REPORT_DIR.mkdir(parents=True, exist_ok=True)


# ============================================================
# 2. CROP NORMALIZATION
# ============================================================

CROP_MAPPING = {
    "potato": "potato",
    "pot": "potato",
    "pot.": "potato",

    "onion": "onion",
    "oni": "onion",
    "oni.": "onion",

    "apple": "apple",
    "app": "apple",
    "app.": "apple",
}


def normalize_crop(value):
    """
    Normalize crop labels by:
    - Removing leading/trailing spaces
    - Converting to lowercase
    - Normalizing abbreviations
    """

    if pd.isna(value):
        return value

    value = str(value).strip().lower()

    return CROP_MAPPING.get(value, value)


# ============================================================
# 3. DUPLICATE REMOVAL
# ============================================================

def remove_duplicates(df, dataset_name):
    """
    Remove exact duplicate rows.
    """

    before = len(df)

    cleaned_df = df.drop_duplicates().copy()

    removed = before - len(cleaned_df)

    print(f"\n{dataset_name} duplicate check")
    print(f"Rows before: {before}")
    print(f"Rows after: {len(cleaned_df)}")
    print(f"Duplicates removed: {removed}")

    return cleaned_df, removed


# ============================================================
# 4. TARGET ANOMALY INVESTIGATION
# ============================================================

def investigate_target(df, dataset_name):
    """
    Identify suspicious spoilage values.

    Candidate rule:
        Values above 30 may be possible x10 errors.

    Original values are preserved in:
        spoilage_original

    Corrected values are stored in:
        spoilage_pct

    NOTE:
        Values are corrected only if:
        - Value > 30
        - Value / 10 falls between 0 and 30
    """

    if TARGET not in df.columns:
        return df, []

    df = df.copy()

    anomalies = []

    suspicious_mask = df[TARGET] > 30

    suspicious_rows = df[suspicious_mask]

    for index, row in suspicious_rows.iterrows():

        original_value = row[TARGET]
        corrected_value = original_value / 10

        possible_x10 = (
            corrected_value >= 0
            and corrected_value <= 30
        )

        anomalies.append({
            "dataset": dataset_name,
            "record_id": row.get("record_id"),
            "original_value": original_value,
            "divided_by_10": corrected_value,
            "possible_x10_error": possible_x10,
            "decision": (
                "corrected_x10"
                if possible_x10
                else "review_required"
            )
        })

    # Preserve original target values before correction
    df["spoilage_original"] = df[TARGET]

    # Apply the suspected x10 correction rule
    correction_mask = (
        (df[TARGET] > 30)
        & ((df[TARGET] / 10) <= 30)
        & ((df[TARGET] / 10) >= 0)
    )

    df.loc[correction_mask, TARGET] = (
        df.loc[correction_mask, TARGET] / 10
    )

    print(f"\n{dataset_name} target investigation")
    print(f"Suspicious values: {len(anomalies)}")
    print(f"Corrected values: {correction_mask.sum()}")

    return df, anomalies


# ============================================================
# 5. STUCK SENSOR INVESTIGATION
# ============================================================

def investigate_stuck_sensors(df, dataset_name):
    """
    Detect constant sensor values across consecutive dates.

    This function does NOT automatically modify sensor values.
    It only generates investigation records.
    """

    sensor_columns = [
        "temp_set_c",
        "humidity_pct",
        "power_cuts_hours",
        "door_openings_per_day",
        "bag_weight_kg",
    ]

    if "date" not in df.columns or "chamber" not in df.columns:
        return []

    temp_df = df.copy()

    temp_df["date"] = pd.to_datetime(
        temp_df["date"],
        errors="coerce"
    )

    findings = []

    for chamber in temp_df["chamber"].dropna().unique():

        chamber_df = temp_df[
            temp_df["chamber"] == chamber
        ].sort_values("date")

        for column in sensor_columns:

            if column not in chamber_df.columns:
                continue

            # Find consecutive dates with identical sensor values
            grouped = chamber_df.groupby(column, dropna=False)

            for sensor_value, group in grouped:

                if len(group) < 7:
                    continue

                dates = group["date"].dropna().sort_values()

                if len(dates) < 7:
                    continue

                consecutive_days = (
                    dates.max() - dates.min()
                ).days

                if consecutive_days >= 6:

                    findings.append({
                        "dataset": dataset_name,
                        "chamber": chamber,
                        "sensor": column,
                        "constant_value": sensor_value,
                        "rows": len(group),
                        "start_date": str(dates.min().date()),
                        "end_date": str(dates.max().date()),
                        "duration_days": consecutive_days,
                        "status": "investigation_required"
                    })

    print(f"\n{dataset_name} sensor investigation")
    print(f"Potential stuck sensor findings: {len(findings)}")

    return findings


# ============================================================
# 6. FEATURE ENGINEERING
# ============================================================

def create_features(df):
    """
    Create date-based features.

    Features:
        month
        day_of_week
        day_of_year

    Original date column is preserved.
    """

    df = df.copy()

    if "date" in df.columns:

        df["date"] = pd.to_datetime(
            df["date"],
            errors="coerce"
        )

        df["month"] = df["date"].dt.month

        df["day_of_week"] = df["date"].dt.dayofweek

        df["day_of_year"] = df["date"].dt.dayofyear

    if "crop" in df.columns:

        df["crop"] = df["crop"].apply(normalize_crop)

    return df


# ============================================================
# 7. DATA VALIDATION
# ============================================================

def validate_cleaned_data(df, dataset_name):
    """
    Perform basic checks after cleaning.
    """

    results = {
        "dataset": dataset_name,
        "rows": len(df),
        "columns": len(df.columns),
        "missing_values": int(df.isna().sum().sum()),
        "duplicate_rows": int(df.duplicated().sum()),
        "crop_categories": (
            sorted(df["crop"].dropna().unique().tolist())
            if "crop" in df.columns
            else []
        ),
    }

    if TARGET in df.columns:

        results["target_min"] = float(df[TARGET].min())

        results["target_max"] = float(df[TARGET].max())

        results["target_negative_count"] = int(
            (df[TARGET] < 0).sum()
        )

        results["target_above_30_count"] = int(
            (df[TARGET] > 30).sum()
        )

    print(f"\n{dataset_name} validation")
    print(json.dumps(results, indent=4))

    return results


# ============================================================
# 8. COMPLETE DATASET CLEANING PIPELINE
# ============================================================

def clean_dataset(df, dataset_name):

    print("\n" + "=" * 60)
    print(f"CLEANING DATASET: {dataset_name.upper()}")
    print("=" * 60)

    # Step 1: Duplicate removal
    df, duplicate_count = remove_duplicates(
        df,
        dataset_name
    )

    # Step 2: Target investigation/correction
    df, target_anomalies = investigate_target(
        df,
        dataset_name
    )

    # Step 3: Sensor investigation
    sensor_findings = investigate_stuck_sensors(
        df,
        dataset_name
    )

    # Step 4: Feature engineering
    df = create_features(df)

    # Step 5: Validation
    validation_results = validate_cleaned_data(
        df,
        dataset_name
    )

    return {
        "data": df,
        "duplicate_count": duplicate_count,
        "target_anomalies": target_anomalies,
        "sensor_findings": sensor_findings,
        "validation": validation_results
    }


# ============================================================
# 9. LOAD DATASETS
# ============================================================

def load_datasets():

    print("=" * 60)
    print("MP142 STAGE 2 DATA CLEANING")
    print("=" * 60)

    train = pd.read_csv(TRAIN_FILE)

    later = pd.read_csv(LATER_FILE)

    holdout = pd.read_csv(HOLDOUT_FILE)

    print("\nRaw datasets loaded successfully")

    print(f"Train: {train.shape}")
    print(f"Later: {later.shape}")
    print(f"Holdout: {holdout.shape}")

    return train, later, holdout


# ============================================================
# 10. SAVE CLEAN DATASETS
# ============================================================

def save_clean_dataset(df, filename):

    output_path = PROCESSED_DIR / filename

    df.to_csv(output_path, index=False)

    print(f"\nDataset saved:")
    print(output_path)

    return output_path


# ============================================================
# 11. SAVE STAGE 2 REPORT
# ============================================================

def save_report(
    train_result,
    later_result,
    holdout_result
):

    report = {

        "stage": 2,

        "stage_name": "Data Cleaning and Feature Engineering",

        "datasets": {

            "train": {
                "duplicates_removed":
                    train_result["duplicate_count"],

                "validation":
                    train_result["validation"],

                "target_anomalies":
                    train_result["target_anomalies"],

                "sensor_findings":
                    train_result["sensor_findings"],
            },

            "later": {
                "duplicates_removed":
                    later_result["duplicate_count"],

                "validation":
                    later_result["validation"],

                "target_anomalies":
                    later_result["target_anomalies"],

                "sensor_findings":
                    later_result["sensor_findings"],
            },

            "holdout": {
                "duplicates_removed":
                    holdout_result["duplicate_count"],

                "validation":
                    holdout_result["validation"],

                "sensor_findings":
                    holdout_result["sensor_findings"],
            },
        }
    }

    report_path = REPORT_DIR / "stage2_cleaning_report.json"

    with open(report_path, "w", encoding="utf-8") as file:

        json.dump(
            report,
            file,
            indent=4,
            default=str
        )

    # Save anomaly investigation records
    target_anomalies = (
        train_result["target_anomalies"]
        + later_result["target_anomalies"]
    )

    if target_anomalies:

        anomalies_df = pd.DataFrame(target_anomalies)

        anomalies_path = (
            REPORT_DIR / "target_anomaly_report.csv"
        )

        anomalies_df.to_csv(
            anomalies_path,
            index=False
        )

    # Save sensor investigation records
    sensor_findings = (
        train_result["sensor_findings"]
        + later_result["sensor_findings"]
        + holdout_result["sensor_findings"]
    )

    if sensor_findings:

        sensor_df = pd.DataFrame(sensor_findings)

        sensor_path = (
            REPORT_DIR / "sensor_investigation_report.csv"
        )

        sensor_df.to_csv(
            sensor_path,
            index=False
        )

    print("\nStage 2 report saved:")
    print(report_path)


# ============================================================
# 12. MAIN EXECUTION
# ============================================================

def main():

    # Load original datasets
    train, later, holdout = load_datasets()

    # Clean train
    train_result = clean_dataset(
        train,
        "train"
    )

    # Clean later
    later_result = clean_dataset(
        later,
        "later"
    )

    # Clean holdout
    holdout_result = clean_dataset(
        holdout,
        "holdout"
    )

    # Save processed datasets
    save_clean_dataset(
        train_result["data"],
        "train_clean.csv"
    )

    save_clean_dataset(
        later_result["data"],
        "later_clean.csv"
    )

    save_clean_dataset(
        holdout_result["data"],
        "holdout_clean.csv"
    )

    # Save reports
    save_report(
        train_result,
        later_result,
        holdout_result
    )

    print("\n" + "=" * 60)
    print("STAGE 2 CLEANING COMPLETED")
    print("=" * 60)

    print("\nGenerated files:")
    print("data/processed/train_clean.csv")
    print("data/processed/later_clean.csv")
    print("data/processed/holdout_clean.csv")
    print("reports/stage2/stage2_cleaning_report.json")
    print("reports/stage2/target_anomaly_report.csv")
    print("reports/stage2/sensor_investigation_report.csv")


if __name__ == "__main__":
    main()
