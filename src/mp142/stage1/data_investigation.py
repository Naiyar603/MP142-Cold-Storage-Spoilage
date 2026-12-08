
"""
MP142 - Cold Storage Spoilage
Original-data investigation for the seven required data issues.

This script reads the original CSV files without modifying them.
Run from the repository root:
    python src/mp142/stage1/data_investigation.py
"""

from pathlib import Path
import json

import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parents[3]

TRAIN_PATH = ROOT / "data" / "raw" / "train.csv"
LATER_PATH = ROOT / "data" / "raw" / "later.csv"
HOLDOUT_PATH = ROOT / "data" / "raw" / "holdout_features.csv"

REPORT_DIR = ROOT / "reports"
REPORT_DIR.mkdir(parents=True, exist_ok=True)

NUMERIC_COLUMNS = [
    "storage_days",
    "temp_set_c",
    "humidity_pct",
    "power_cuts_hours",
    "bag_weight_kg",
    "door_openings_per_day",
]

TARGET = "spoilage_pct"


def load_data():
    """Load the original datasets without changing their contents."""
    for path in [TRAIN_PATH, LATER_PATH, HOLDOUT_PATH]:
        if not path.exists():
            raise FileNotFoundError(f"Required file not found: {path}")

    train = pd.read_csv(TRAIN_PATH)
    later = pd.read_csv(LATER_PATH)
    holdout = pd.read_csv(HOLDOUT_PATH)

    print("\n========== DATASET SIZES ==========")
    print("Train:", train.shape)
    print("Later:", later.shape)
    print("Holdout:", holdout.shape)

    return train, later, holdout


def investigate_leakage(train, holdout):
    print("\n========== 1. LEAKAGE INVESTIGATION ==========")

    train_features = set(train.columns) - {TARGET}
    holdout_features = set(holdout.columns)

    train_only = sorted(train_features - holdout_features)
    holdout_only = sorted(holdout_features - train_features)

    print("Train-only feature columns:", train_only)
    print("Holdout-only feature columns:", holdout_only)

    correlations = (
        train.corr(numeric_only=True)[TARGET]
        .drop(TARGET)
        .sort_values(key=lambda x: x.abs(), ascending=False)
    )

    print("\nNumeric feature correlations with target:")
    print(correlations.to_string())

    print(
        "\nIMPORTANT: Column availability and correlation are evidence, "
        "not by themselves proof of semantic leakage."
    )

    return {
        "train_only_columns": train_only,
        "holdout_only_columns": holdout_only,
        "correlations_with_target": correlations.to_dict(),
    }



def investigate_unit_mixup(train):
    print("\n========== 2. UNIT MIX-UP INVESTIGATION ==========")

    stats = train.groupby("chamber")[NUMERIC_COLUMNS].agg(
        ["min", "mean", "max"]
    )

    print(stats.to_string())

    print("\nCompare each chamber's min, mean and max.")
    print("Look for exact unit-conversion factors such as 10, 12, 60, 100 or 1000.")

    # Convert multi-level column names into normal strings for JSON.
    stats.columns = [
        f"{column}_{statistic}"
        for column, statistic in stats.columns
    ]

    stats = stats.reset_index()

    return stats.round(6).to_dict(orient="records")



def investigate_sentinels(train):
    print("\n========== 3. SENTINEL VALUE INVESTIGATION ==========")

    results = {}

    for column in NUMERIC_COLUMNS + [TARGET]:
        counts = train[column].value_counts(dropna=False)
        repeated_extremes = counts[
            (counts.index.astype(str).isin(
                ["-1", "-999", "999", "9999", "-9999"]
            ))
        ]

        if not repeated_extremes.empty:
            results[column] = {
                str(k): int(v)
                for k, v in repeated_extremes.items()
            }

        print(f"\n{column}:")
        print("Minimum:", train[column].min())
        print("Maximum:", train[column].max())
        print("Repeated common values:")
        print(counts.head(10).to_string())

    print("\nCandidate sentinel values:", results)
    return results


def investigate_duplicates(train):
    print("\n========== 4. DUPLICATE ROW INVESTIGATION ==========")

    duplicate_count = int(train.duplicated().sum())
    duplicate_ids = (
        train.loc[train.duplicated(keep=False), "record_id"]
        .value_counts()
        .to_dict()
    )

    print("Extra duplicate rows:", duplicate_count)
    print("Repeated record IDs:", len(duplicate_ids))

    return {
        "extra_duplicate_rows": duplicate_count,
        "repeated_record_ids": {
            str(k): int(v) for k, v in duplicate_ids.items()
        },
    }


def investigate_stuck_sensor(train):
    print("\n========== 5. STUCK SENSOR INVESTIGATION ==========")

    df = train.copy()
    df["date"] = pd.to_datetime(df["date"], errors="coerce")
    results = []

    for chamber, group in df.groupby("chamber"):
        group = group.sort_values("date")

        for column in NUMERIC_COLUMNS:
            # Identify consecutive equal readings in date-sorted rows.
            changed = group[column].ne(group[column].shift())
            run_id = changed.cumsum()

            runs = group.groupby(run_id).agg(
                value=(column, "first"),
                row_count=(column, "size"),
                start_date=("date", "min"),
                end_date=("date", "max"),
            )

            # Keep only repeated readings that span at least 7 calendar days.
            for _, run in runs.iterrows():
                duration = (run["end_date"] - run["start_date"]).days

                if run["row_count"] >= 5 and duration >= 7:
                    item = {
                        "chamber": chamber,
                        "column": column,
                        "value": float(run["value"]),
                        "rows": int(run["row_count"]),
                        "start_date": run["start_date"].strftime("%Y-%m-%d"),
                        "end_date": run["end_date"].strftime("%Y-%m-%d"),
                        "duration_days": int(duration),
                    }
                    results.append(item)
                    print(item)

    if not results:
        print("No candidate repeated-reading runs found.")

    return results


def investigate_target_typos(train):
    print("\n========== 6. TARGET TYPO INVESTIGATION ==========")

    values = train[TARGET].dropna()

    # The handbook describes target values entered 10 times too large.
    candidates = train.loc[values.index].loc[
        train.loc[values.index, TARGET] > 30,
        ["record_id", TARGET],
    ].copy()

    candidates["possible_corrected_value"] = (
        candidates[TARGET] / 10
    )

    print("Rows with target above 30:", len(candidates))
    print(candidates.to_string(index=False))

    return {
        "candidate_count": int(len(candidates)),
        "candidate_records": candidates.to_dict(orient="records"),
    }


def investigate_spelling_variants(train, later):
    print("\n========== 7. SPELLING VARIANT INVESTIGATION ==========")

    results = {}

    for column in train.select_dtypes(include=["object"]).columns:
        if column in ["record_id", "date"]:
            continue

        train_values = train[column].value_counts(dropna=False)
        later_values = later[column].value_counts(dropna=False)

        print(f"\nColumn: {column}")
        print("Training values:")
        print(train_values.to_string())
        print("\nLater values:")
        print(later_values.to_string())

        results[column] = {
            "training_levels": int(train[column].nunique()),
            "later_levels": int(later[column].nunique()),
            "training_counts": {
                str(k): int(v) for k, v in train_values.items()
            },
            "later_counts": {
                str(k): int(v) for k, v in later_values.items()
            },
        }

    return results


def main():
    train, later, holdout = load_data()

    report = {
        "dataset_shapes": {
            "train": list(train.shape),
            "later": list(later.shape),
            "holdout": list(holdout.shape),
        },
        "leakage": investigate_leakage(train, holdout),
        "unit_mixup": investigate_unit_mixup(train),
        "sentinels": investigate_sentinels(train),
        "duplicates": investigate_duplicates(train),
        "stuck_sensor_candidates": investigate_stuck_sensor(train),
        "target_typos": investigate_target_typos(train),
        "spelling_variants": investigate_spelling_variants(
            train, later
        ),
    }

    output_path = REPORT_DIR / "data_investigation.json"

    with open(output_path, "w", encoding="utf-8") as file:
        json.dump(report, file, indent=4, default=str)

    print("\n========================================")
    print("INVESTIGATION COMPLETED")
    print("Report saved to:", output_path)
    print("Original CSV files were not modified.")
    print("========================================")


if __name__ == "__main__":
    main()