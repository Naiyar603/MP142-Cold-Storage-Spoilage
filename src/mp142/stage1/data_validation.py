
from pathlib import Path
import csv
import pandas as pd
import numpy as np
import json


# =========================================================
# PROJECT PATHS
# =========================================================

ROOT = Path(__file__).resolve().parents[3]

RAW_DIR = ROOT / "data" / "raw"
REPORT_DIR = ROOT / "reports"

TRAIN_PATH = RAW_DIR / "train.csv"
LATER_PATH = RAW_DIR / "later.csv"
HOLDOUT_PATH = RAW_DIR / "holdout_features.csv"

TARGET = "spoilage_pct"


# =========================================================
# EXPECTED SCHEMA
# =========================================================

FEATURE_COLUMNS = [
    "record_id",
    "date",
    "storage_days",
    "temp_set_c",
    "humidity_pct",
    "power_cuts_hours",
    "bag_weight_kg",
    "door_openings_per_day",
    "crop",
    "chamber",
]

TRAIN_COLUMNS = FEATURE_COLUMNS + [TARGET]
HOLDOUT_COLUMNS = FEATURE_COLUMNS

NUMERIC_COLUMNS = [
    "storage_days",
    "temp_set_c",
    "humidity_pct",
    "power_cuts_hours",
    "bag_weight_kg",
    "door_openings_per_day",
    TARGET,
]

CATEGORICAL_COLUMNS = [
    "crop",
    "chamber",
]

VALUE_RANGES = {
    "storage_days": (1, 1000),
    "temp_set_c": (-10, 30),
    "humidity_pct": (0, 100),
    "power_cuts_hours": (0, 1000),
    "bag_weight_kg": (0, 1000),
    "door_openings_per_day": (0, 500),
    "spoilage_pct": (0, 100),
}


def _report_value(value):
    """Represent infinities as strings so report samples are valid JSON."""
    if isinstance(value, (float, np.floating)) and np.isinf(value):
        return "Infinity" if value > 0 else "-Infinity"
    return value


# =========================================================
# LOAD DATA
# =========================================================

def load_datasets():
    """Load the splits while retaining duplicate CSV header names."""

    required_files = [
        TRAIN_PATH,
        LATER_PATH,
        HOLDOUT_PATH,
    ]

    for file_path in required_files:
        if not file_path.exists():
            raise FileNotFoundError(
                f"Dataset not found: {file_path}"
            )

    datasets = []
    for file_path in required_files:
        dataset = pd.read_csv(file_path)
        with file_path.open(encoding="utf-8-sig", newline="") as file:
            header = next(row for row in csv.reader(file) if row)
        # Pandas suffixes duplicate names when it reads a CSV.
        if len(set(header)) < len(header):
            dataset.columns = header
        datasets.append(dataset)
    return tuple(datasets)


# =========================================================
# SCHEMA VALIDATION
# =========================================================

def validate_schema(df, expected_columns):
    """Report missing, unexpected, and duplicate column names."""

    actual_columns = df.columns.tolist()
    duplicate_columns = df.columns[df.columns.duplicated()].unique().tolist()

    missing_columns = [
        column
        for column in expected_columns
        if column not in actual_columns
    ]

    unexpected_columns = [
        column
        for column in actual_columns
        if column not in expected_columns
    ]

    return {
        "expected_columns": expected_columns,
        "actual_columns": actual_columns,
        "missing_columns": missing_columns,
        "unexpected_columns": unexpected_columns,
        "duplicate_columns": duplicate_columns,
        "schema_valid": (
            len(missing_columns) == 0
            and len(unexpected_columns) == 0
            and not duplicate_columns
        ),
    }


# =========================================================
# MISSING VALUE VALIDATION
# =========================================================

def validate_missing_values(df):
    """Count all missing cells and summarize the first occurrence of each name."""

    missing_count = df.isna().sum()

    missing_percentage = (
        df.isna().mean().fillna(0) * 100
    ).round(2)

    report = {}

    for position, column in enumerate(df.columns):
        if column in report:
            continue

        report[column] = {
            "missing_count": int(
                missing_count.iloc[position]
            ),
            "missing_percentage": float(
                missing_percentage.iloc[position]
            ),
        }

    return {
        "column_report": report,
        "total_missing_cells": int(
            missing_count.sum()
        ),
    }


# =========================================================
# DUPLICATE VALIDATION
# =========================================================

def validate_duplicates(df):
    """Check complete rows and the first record ID column for duplicates."""

    exact_duplicates = int(
        df.duplicated().sum()
    )

    duplicate_ids = 0
    duplicate_id_values = []

    if "record_id" in df.columns:

        record_ids = df.loc[:, df.columns == "record_id"].iloc[:, 0]
        duplicate_mask = record_ids.duplicated(
            keep=False
        )

        duplicate_ids = int(
            record_ids.duplicated().sum()
        )

        duplicate_id_values = (
            record_ids[duplicate_mask]
            .dropna()
            .unique()
            .tolist()
        )

    return {
        "exact_duplicate_rows": exact_duplicates,
        "duplicate_record_id_count": duplicate_ids,
        "duplicate_record_ids": [_report_value(value) for value in duplicate_id_values],
    }


# =========================================================
# DATA TYPE VALIDATION
# =========================================================

def validate_data_types(df):

    issues = {}

    for column in NUMERIC_COLUMNS:

        if column not in df.columns:
            continue

        if not pd.api.types.is_numeric_dtype(
            df[column]
        ):

            issues[column] = (
                f"Expected numeric dtype, "
                f"found {df[column].dtype}"
            )

    if "date" in df.columns:

        parsed_dates = pd.to_datetime(
            df["date"],
            errors="coerce"
        )

        invalid_dates = int(
            parsed_dates.isna().sum()
        )

        if invalid_dates > 0:

            issues["date"] = {
                "invalid_date_count": invalid_dates
            }

    return issues


# =========================================================
# NUMERIC RANGE VALIDATION
# =========================================================

def validate_ranges(df):
    """Count non-numeric, infinite, and out-of-range entries in expected columns."""

    report = {}

    for column, limits in VALUE_RANGES.items():

        if column not in df.columns:
            continue

        lower, upper = limits

        original = df[column]
        values = pd.to_numeric(original, errors="coerce")
        non_numeric = original.notna() & values.isna()
        infinite = values.isin([np.inf, -np.inf])
        out_of_range = ((values < lower) | (values > upper)) & ~infinite
        invalid = non_numeric | infinite | out_of_range

        if invalid.any():
            sample = values.astype(object).where(~non_numeric, original)

            report[column] = {
                "expected_range": [
                    lower,
                    upper
                ],
                "invalid_count": int(invalid.sum()),
                "non_numeric_count": int(non_numeric.sum()),
                "infinite_count": int(infinite.sum()),
                "out_of_range_count": int(out_of_range.sum()),
                "sample_values": [
                    _report_value(value) for value in sample[invalid].head(10).tolist()
                ],
            }

    return report


# =========================================================
# CATEGORY VALIDATION
# =========================================================

def validate_categories(df):
    """List distinct non-missing category values in a JSON-safe form."""

    report = {}

    for column in CATEGORICAL_COLUMNS:

        if column not in df.columns:
            continue

        values = (
            df[column]
            .dropna()
            .unique()
            .tolist()
        )

        report[column] = {
            "unique_count": len(values),
            "unique_values": [_report_value(value) for value in values],
        }

    return report


# =========================================================
# DATE VALIDATION
# =========================================================

def validate_dates(df):

    if "date" not in df.columns:

        return {
            "date_column_missing": True
        }

    dates = pd.to_datetime(
        df["date"],
        errors="coerce"
    )

    valid_dates = dates.dropna()

    return {
        "invalid_dates": int(
            dates.isna().sum()
        ),
        "minimum_date": (
            str(valid_dates.min().date())
            if len(valid_dates) > 0
            else None
        ),
        "maximum_date": (
            str(valid_dates.max().date())
            if len(valid_dates) > 0
            else None
        ),
    }


# =========================================================
# NUMERIC SUMMARY
# =========================================================

def numeric_summary(df):
    """Summarize finite numeric data and use null for undefined statistics."""

    numeric_data = df.select_dtypes(
        include=np.number
    )

    if numeric_data.empty:
        return {}

    summary = numeric_data.where(np.isfinite(numeric_data)).describe().round(4)

    return summary.astype(object).where(np.isfinite(summary), None).to_dict()


# =========================================================
# VALIDATE ONE DATASET
# =========================================================

def validate_dataset(
    df,
    dataset_name,
    expected_columns
):
    """Use the first column for checks keyed by name when a name repeats."""
    named_columns = df.loc[:, ~df.columns.duplicated()]

    return {
        "dataset_name": dataset_name,
        "rows": int(df.shape[0]),
        "columns": int(df.shape[1]),
        "schema": validate_schema(
            df,
            expected_columns
        ),
        "missing_values": validate_missing_values(
            df
        ),
        "duplicates": validate_duplicates(
            df
        ),
        "data_types": validate_data_types(
            named_columns
        ),
        "range_issues": validate_ranges(
            named_columns
        ),
        "categories": validate_categories(
            named_columns
        ),
        "dates": validate_dates(
            named_columns
        ),
        "numeric_summary": numeric_summary(
            named_columns
        ),
    }


# =========================================================
# FULL VALIDATION
# =========================================================

def run_validation():
    """Validate each split and write the JSON report."""

    train, later, holdout = load_datasets()

    results = {
        "train": validate_dataset(
            train,
            "train",
            TRAIN_COLUMNS
        ),
        "later": validate_dataset(
            later,
            "later",
            TRAIN_COLUMNS
        ),
        "holdout": validate_dataset(
            holdout,
            "holdout",
            HOLDOUT_COLUMNS
        ),
    }

    # Cross-dataset schema checks

    results["cross_dataset"] = {
        "train_later_schema_match": (
            train.columns.tolist()
            == later.columns.tolist()
        ),
        "train_holdout_features_match": (
            [
                column
                for column in train.columns
                if column != TARGET
            ]
            == holdout.columns.tolist()
        ),
    }

    REPORT_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    report_path = (
        REPORT_DIR
        / "stage1_validation_report.json"
    )

    with open(
        report_path,
        "w",
        encoding="utf-8"
    ) as file:

        json.dump(
            results,
            file,
            indent=4,
            default=str,
            allow_nan=False
        )

    print("=" * 60)
    print("MP142 DATA VALIDATION")
    print("=" * 60)

    for name, result in results.items():

        if name == "cross_dataset":
            continue

        print(f"\nDataset: {name}")
        print("Rows:", result["rows"])
        print("Columns:", result["columns"])

        print(
            "Schema:",
            "PASS"
            if result["schema"]["schema_valid"]
            else "FAIL"
        )

        print(
            "Missing cells:",
            result["missing_values"][
                "total_missing_cells"
            ]
        )

        print(
            "Exact duplicates:",
            result["duplicates"][
                "exact_duplicate_rows"
            ]
        )

    print("\nCross-dataset checks:")
    print(results["cross_dataset"])

    print(
        "\nReport saved to:",
        report_path
    )

    return results


if __name__ == "__main__":
    run_validation()



"python -m src.mp142.stage1.data_validation"
